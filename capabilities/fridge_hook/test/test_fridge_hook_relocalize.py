"""relocalize: the close measures the wheelchair's move since the open with the scene camera (close_base's look)."""

import json

import numpy as np
import pytest

from fridge_hook import constants as F
from fridge_hook import relocalize
from fridge_hook._door import common as dc


def _r2(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _pose(origin, yaw, move):
    """A fridge point and heading after the rigid move (dx, dy, yaw) of the base frame."""
    return _r2(move[2]) @ np.asarray(origin, float) + np.asarray(move[:2], float), yaw + move[2]


def _seen(at, yaw, error):
    """What a camera whose pose on the chair is off by `error` (dx, dy, yaw) reports for a fridge pose."""
    p, a = _pose(at, yaw, error)
    return {"at": list(p), "yaw": float(a), "open_deg": 93.0, "front_m": 0.6}


DOOR = {"hinge": [0.93, 0.19, 0.44], "closed_normal": [-1.0, 0.03, 0.0], "door_open_deg": 92.0, "open_sign": -1.0}


@pytest.mark.parametrize("move", [(0.0, 0.0, 0.0), (0.12, -0.30, np.radians(-4.4)), (-0.25, 0.10, np.radians(6.0))])
def test_the_move_drops_the_scene_cameras_own_pose_error(move):
    # the scene camera on 12-09 saw the cabinet front ~9 deg turned from the arm's (the wrist's door file): the move,
    # measured in the fridge's own frame and laid onto the door file's, is the true one
    error = (0.12, -0.15, np.radians(9.0))
    front_yaw = float(np.arctan2(DOOR["closed_normal"][1], DOOR["closed_normal"][0]))
    # find_door's hinge, a few cm off the door file's (another estimate of the same hinge)
    meet = np.asarray(DOOR["hinge"][:2]) + np.array([-0.03, 0.02])
    ref = _seen(meet, front_yaw, error)
    cur_p, cur_a = _pose(meet, front_yaw, move)
    cur = _seen(cur_p, cur_a, error)
    x = relocalize.fridge_move(ref, cur, DOOR)
    hinge_true = _pose(DOOR["hinge"][:2], 0.0, move)[0]
    hinge = relocalize.moved_door(DOOR, x)["hinge"][:2]
    assert np.degrees(abs(x[2] - move[2])) < 1e-6
    # what is left: the turn times the distance between the two hinge estimates
    offset = np.linalg.norm(meet - np.asarray(DOOR["hinge"][:2]))
    assert np.linalg.norm(np.asarray(hinge) - hinge_true) <= offset * abs(move[2]) + 1e-6


def test_moved_door_carries_points_and_the_normal():
    x = (0.1, -0.2, np.radians(90.0))
    out = relocalize.moved_door(DOOR, x)
    assert np.allclose(out["hinge"], [0.1 - 0.19, -0.2 + 0.93, 0.44])
    assert np.allclose(out["closed_normal"], [-0.03, -1.0, 0.0])
    assert out["door_open_deg"] == DOOR["door_open_deg"]


def test_a_move_beyond_the_limits_or_a_swung_door_is_not_trusted():
    ref = {"at": [0.8, 0.3], "yaw": np.pi, "open_deg": 93.0, "front_m": 0.6}
    assert relocalize.trusted((0.1, 0.1, 0.02), ref, dict(ref, open_deg=97.0)) == ""
    assert "cm" in relocalize.trusted((F.RELOC_MAX_MOVE_M + 0.01, 0.0, 0.0), ref, ref)
    assert "turn" in relocalize.trusted((0.0, 0.0, np.radians(F.RELOC_MAX_TURN_DEG + 1)), ref, ref)
    swung = dict(ref, open_deg=93.0 - F.RELOC_MAX_DOOR_SWING_DEG - 1)
    assert "door is open" in relocalize.trusted((0.0, 0.0, 0.0), ref, swung)


class _Cam:
    def __init__(self, frame=None, fail=False):
        self.frame, self.fail, self.fresh = frame, fail, 0

    def require_frames_after_now(self):
        self.fresh += 1

    def grab(self, timeout_s=None):
        if self.fail:
            raise RuntimeError("no frames")
        return self.frame


FRAME = {"depth_mm": np.full((4, 6), 1500.0, np.float32), "K": np.eye(3), "base_T_cam": np.eye(4)}


@pytest.fixture
def door_file(tmp_path, monkeypatch):
    monkeypatch.setattr(dc, "DOOR_FILE", tmp_path / "door.json")
    dc.DOOR_FILE.write_text(json.dumps(DOOR))
    return dc.DOOR_FILE


def test_the_open_keeps_one_fresh_scene_frame_and_never_raises(door_file):
    cam = _Cam(FRAME)
    relocalize.capture_reference(cam)
    ref = np.load(relocalize.ref_file())
    assert cam.fresh == 1 and ref["depth_mm"].shape == (4, 6)
    assert np.allclose(ref["hinge"], DOOR["hinge"])
    relocalize.capture_reference(_Cam(fail=True))  # says so, keeps nothing
    assert not relocalize.ref_file().exists()


def test_without_a_camera_or_a_reference_the_close_plans_on_the_door_file(door_file):
    assert relocalize.relocalize(None, DOOR) == (DOOR, None)
    assert relocalize.relocalize(_Cam(FRAME), DOOR) == (DOOR, None)  # no reference
    np.savez(relocalize.ref_file(), points=np.zeros((3, 3)), hinge=np.asarray(DOOR["hinge"]))  # the wrist's, older
    assert relocalize.relocalize(_Cam(FRAME), DOOR) == (DOOR, None)
    relocalize.capture_reference(_Cam(FRAME))
    other = dict(DOOR, hinge=[0.5, 0.0, 0.44])  # a door file the reference was not taken with
    assert relocalize.relocalize(_Cam(FRAME), other) == (other, None)


def test_the_close_carries_the_door_file_by_the_measured_move(door_file, monkeypatch):
    relocalize.capture_reference(_Cam(FRAME))
    ref = {"at": [0.78, 0.29], "yaw": np.radians(-173.0), "open_deg": 93.0, "front_m": 0.6}
    cur = {"at": [0.78, 0.29 - 0.10], "yaw": np.radians(-173.0), "open_deg": 94.0, "front_m": 0.6}
    seen = []
    monkeypatch.setattr(relocalize, "_looks", lambda frames, poll: seen.append(frames) or [ref, cur])
    moved, x = relocalize.relocalize(_Cam(FRAME), DOOR, poll=lambda: None)
    assert len(seen[0]) == 2 and abs(np.hypot(x[0], x[1]) - 0.10) < 1e-6 and abs(x[2]) < 1e-9
    assert np.linalg.norm(np.asarray(moved["hinge"][:2]) - DOOR["hinge"][:2]) == pytest.approx(0.10)


@pytest.mark.parametrize("which", [0, 1])
def test_no_door_in_either_look_refuses(door_file, monkeypatch, which):
    relocalize.capture_reference(_Cam(FRAME))
    found = {"at": [0.78, 0.29], "yaw": np.pi, "open_deg": 93.0, "front_m": 0.6}
    looks = [found, found]
    looks[which] = None
    monkeypatch.setattr(relocalize, "_looks", lambda frames, poll: looks)
    with pytest.raises(dc.Refused, match="no open door and cabinet front"):
        relocalize.relocalize(_Cam(FRAME), DOOR)


def test_no_scene_frame_refuses(door_file):
    relocalize.capture_reference(_Cam(FRAME))
    with pytest.raises(dc.Refused, match="no frames"):
        relocalize.relocalize(_Cam(fail=True), DOOR)


def test_the_looks_run_in_forked_children_at_once(monkeypatch):
    monkeypatch.setattr(relocalize, "look", lambda frame: {"seen": float(frame["depth_mm"].mean())})
    out = relocalize._looks([FRAME, dict(FRAME, depth_mm=FRAME["depth_mm"] * 2)], poll=lambda: None)
    assert out == [{"seen": 1500.0}, {"seen": 3000.0}]
