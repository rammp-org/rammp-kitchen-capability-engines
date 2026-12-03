"""look_from_scene: the look pose from where the scene camera sees the handle
(fridge.scene_look), and go_to_start's use of it."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fridge_hook import scene_look
from fridge_hook._door import common as dc
from fridge_hook._door import open_door as shared
from fridge_hook.kinematics import Chain
from scipy.spatial.transform import Rotation as R

CHAIN = Chain(Path("/fixtures/urdf/flatbot.urdf").read_text())
# the chair's start_joints_deg and tool <- wrist camera optical of 2026-12-01 (its static TF)
REFERENCE = np.radians([65.96, -49.42, -122.8, -130.55, 132.09, 104.52, 4.2])
TOOL_T_CAM = np.eye(4)
TOOL_T_CAM[:3, :3] = R.from_euler("xyz", [3.026, -0.702, 179.024], degrees=True).as_matrix()
TOOL_T_CAM[:3, 3] = [-0.003, 0.063, -0.121]
PARKS = [  # the handle (arm_mount): 2026-11-30's park, and the corners of 2026-12-01's
    (0.682, 0.038, 0.307),
    (0.745, -0.063, 0.332),
    (0.745, -0.109, 0.367),
    (0.781, -0.063, 0.332),
    (0.781, -0.109, 0.367),
]


def test_the_camera_stands_off_the_handle_above_it_aimed_at_it_with_the_image_level():
    handle = np.array([0.76, -0.09, 0.35])
    T = scene_look.camera_pose(handle, 0.45, 0.20)
    np.testing.assert_allclose(T[:3, 3], [0.31, -0.09, 0.55])
    in_camera = np.linalg.inv(T) @ np.r_[handle, 1.0]
    np.testing.assert_allclose(in_camera[:2], 0.0, atol=1e-9)  # on the optical axis
    assert in_camera[2] == pytest.approx(np.hypot(0.45, 0.20))
    assert T[2, 0] == pytest.approx(0.0)  # image right is horizontal ...
    assert T[1, 0] < 0 and T[2, 1] < 0  # ... the arm's -y, and image down is down
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0)


@pytest.mark.parametrize("handle", PARKS)
def test_the_look_joints_put_the_camera_there_in_the_reference_configuration(handle):
    q, why = scene_look.look_joints(CHAIN, handle, TOOL_T_CAM, REFERENCE)
    assert q is not None, why
    pos, quat = CHAIN.pose(q)
    cam = scene_look.pose_matrix(np.r_[pos, quat]) @ TOOL_T_CAM
    np.testing.assert_allclose(cam, scene_look.camera_pose(handle), atol=3e-3)
    off = np.degrees(np.abs(q - REFERENCE))
    assert (
        off <= 20.0
    ).all()  # the same arm configuration: no joint more than 20 deg away on these parks


def test_a_handle_whose_look_is_far_from_the_reference_joints_is_refused():
    q, why = scene_look.look_joints(CHAIN, (0.70, -0.25, 0.30), TOOL_T_CAM, REFERENCE)
    assert q is None
    assert "from the reference look pose" in why or "limit" in why or "converge" in why


def test_the_scene_handle_does_not_compare_the_two_looks_door_normals(monkeypatch):
    seen = []
    monkeypatch.setattr(shared, "NORMAL_AGREE_DEG", 3.0)
    monkeypatch.setattr(
        shared,
        "detect_handle",
        lambda: (seen.append(shared.NORMAL_AGREE_DEG), "handle")[1:] + (None,) * 5,
    )
    assert scene_look.scene_handle() == "handle"
    assert seen == [None] and shared.NORMAL_AGREE_DEG == 3.0


@pytest.fixture
def cap(monkeypatch):
    """fridge.node's _look_from_scene on a stand-in capability: cameras that give one wrist
    frame, the arm at the reference joints."""
    for name in ("open3d", "message_filters"):
        if importlib.util.find_spec(name) is None:
            monkeypatch.setitem(sys.modules, name, MagicMock())
    from fridge_hook import node

    pos, quat = CHAIN.pose(REFERENCE)
    tool = scene_look.pose_matrix(np.r_[pos, quat])
    wrist = MagicMock()
    wrist.grab.return_value = {"base_T_cam": tool @ TOOL_T_CAM}
    monkeypatch.setattr(node, "WristCamera", lambda *a, **k: wrist)
    monkeypatch.setattr(dc, "set_camera", lambda camera: None)
    monkeypatch.setattr(dc, "set_output", lambda fn: None)
    monkeypatch.setattr(
        shared, "configure", lambda **values: None
    )  # the node's own, done at its start
    said = []
    self = SimpleNamespace(
        cfg=dict(detect_camera="wrist", camera_frame="", look_standoff_m=0.45, look_height_m=0.20),
        _fk=CHAIN,
        detect_topics=("c", "i", "d"),
        arm=SimpleNamespace(get_state=lambda: {"ee_pos": np.r_[pos, quat]}),
        get_logger=lambda: SimpleNamespace(info=said.append),
        _open_scene_camera=lambda camera, checkpoint: MagicMock(),
    )
    ctx = SimpleNamespace(checkpoint=lambda: None)
    return lambda: node.Capability._look_from_scene(self, ctx, REFERENCE), wrist, said


def test_go_to_start_takes_the_scene_cameras_look_joints(cap, monkeypatch):
    look, _, said = cap
    monkeypatch.setattr(scene_look, "scene_handle", lambda: np.array(PARKS[1]))
    q = look()
    expected, _ = scene_look.look_joints(CHAIN, PARKS[1], TOOL_T_CAM, REFERENCE)
    np.testing.assert_allclose(q, expected, atol=1e-6)
    assert not np.allclose(q, REFERENCE, atol=np.radians(2.0))
    assert "from the scene camera; look joints" in said[-1]


@pytest.mark.parametrize("why", ["no scene detection", "no wrist transform", "look out of bounds"])
def test_go_to_start_keeps_the_fixed_joints_when_the_scene_look_cannot_be_used(
    cap, monkeypatch, why
):
    look, wrist, said = cap
    monkeypatch.setattr(scene_look, "scene_handle", lambda: np.array(PARKS[1]))
    if why == "no scene detection":

        def refused():
            raise dc.Refused("No two of 5 detections agreed within 3 cm -- refusing.")

        monkeypatch.setattr(scene_look, "scene_handle", refused)
    elif why == "no wrist transform":
        wrist.grab.return_value = {"base_T_cam": None}
    else:
        monkeypatch.setattr(scene_look, "scene_handle", lambda: np.array([0.70, -0.25, 0.30]))
    assert look() is REFERENCE
    assert said[-1].endswith("-- the look pose is start_joints_deg")
