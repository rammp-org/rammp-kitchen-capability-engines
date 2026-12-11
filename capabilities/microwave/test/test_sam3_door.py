"""sam3_door: the close's door from SAM 3's microwave body on the scene camera."""

from pathlib import Path

import numpy as np
import pytest

from microwave import close_door as cd
from microwave import sam3_door as sd

FIX = np.load(Path(__file__).parent / "fixtures" / "sam3_body_points.npz")


def test_the_body_is_the_microwave_less_its_door():
    mw = np.zeros((40, 60), bool)
    mw[10:30, 10:50] = True
    door = np.zeros_like(mw)
    door[5:35, 0:22] = True  # the open door, overlapping the body's hinge side
    body = sd.body_mask([(0.9, mw), (0.4, np.ones_like(mw))], [(0.9, door)])
    assert body.any() and not (body & door).any()
    assert not body[:, : 22 + sd.DOOR_DILATE_PX].any()  # the door's edge (grown) out too
    assert body[20, 35]


def test_a_door_mask_over_the_whole_microwave_is_not_taken_out():
    mw = np.zeros((40, 60), bool)
    mw[10:30, 10:50] = True
    body = sd.body_mask([(0.9, mw)], [(0.8, mw.copy())])  # SAM 3 calling the whole microwave a door
    assert body.sum() > 0.7 * mw.sum()


def test_no_microwave_no_body():
    assert sd.body_mask([], [(0.9, np.ones((4, 4), bool))]) is None


def test_an_open_put_the_door_where_the_wrist_measured_it():
    """10:45 on 12-10: SAM 3's body after the push-open (6000 of its points) vs the door the open had just measured
    with the wrist camera: within 1 cm and 2 deg."""
    door = sd.door_from_body(sd.measure(FIX["open_1210"]))
    h, n = np.array(door["closed_handle"]), np.array(door["closed_normal"][:2])
    g, gn = FIX["open_1210_handle"], FIX["open_1210_normal"][:2]
    assert np.linalg.norm(h - g) < 0.01
    assert np.degrees(np.arccos(np.clip(n @ gn / np.linalg.norm(gn), -1, 1))) < 2.0


def test_a_close_put_the_door_where_the_hand_met_it():
    """08:20 on 12-11: the seat met the shut door 7.7 cm along its line; that point is within 2.5 cm of this door's
    closed handle along the door's normal."""
    door = sd.door_from_body(sd.measure(FIX["close_1211"]))
    near, end = np.array([0.626, -0.055]), np.array([0.743, -0.025])
    u = (end - near) / np.linalg.norm(end - near)
    hit = near + 0.077 * u
    behind = float((hit - np.array(door["closed_handle"][:2])) @ -np.array(door["closed_normal"][:2]))
    assert -0.01 < behind < 0.025


def test_no_side_wall_in_view_is_no_door():
    """08:16 on 12-11: the chair 0.9 m off, the camera on the microwave head-on: no right side wall, no door (the
    front alone gives the heading only to +-12 deg)."""
    with pytest.raises(sd.NoMicrowave, match="right side wall"):
        sd.measure(FIX["headon_1211"])


def test_too_few_points_is_no_door():
    with pytest.raises(sd.NoMicrowave):
        sd.measure(FIX["open_1210"][:100])


def test_the_door_is_one_the_close_plans_on():
    door = sd.mock_door()
    df = cd.door_frame(door, cd.OPEN_DEG)
    assert df["deg"] == cd.OPEN_DEG
    assert df["u_h"] == pytest.approx(-sd.DOOR_PIVOT_M[0], abs=1e-6)  # the handle from the hinge
    assert df["face"] == pytest.approx(sd.DOOR_FACE_M, abs=1e-6)
    assert df["z"][1] - df["z"][0] == pytest.approx(sd.DOOR_Z_M[1] - sd.DOOR_Z_M[0])
    assert np.allclose(door["closed_handle"][:2], [0.70, -0.23], atol=0.005)


def test_cloud_puts_pixels_in_the_arm_frame():
    depth = np.full((4, 4), 1000, np.uint16)
    K = np.array([[100.0, 0, 2], [0, 100.0, 2], [0, 0, 1]])
    T = np.eye(4)
    T[:3, 3] = [0.1, 0.0, 0.0]
    mask = np.zeros((4, 4), bool)
    mask[2, 2] = True
    assert np.allclose(sd.cloud(depth, K, T, mask), [[0.1, 0.0, 1.0]])
