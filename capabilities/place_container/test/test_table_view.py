"""place_here's picture picker (place_container.table_view) on the made-up table (spots.synthetic_scene): no ROS."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from place_container import spots, table_view

R = 0.087  # the container's footprint


def view(scene=None, **kw):
    return table_view.fuse([scene or spots.synthetic_scene()], footprint_r=R, reach=(0.5, 1.1), **kw)


def test_the_table_and_the_spot_with_the_most_room():
    v = view()
    assert not v.problem
    assert spots.plane_z(v.plane, 0.8, 0.0) == pytest.approx(spots.MOCK_TABLE["z"], abs=0.002)
    x, y = v.spot["x"], v.spot["y"]
    assert v.spot["z"] == pytest.approx(spots.MOCK_TABLE["z"], abs=0.002)
    assert 0.5 <= np.hypot(x, y) <= 1.1
    for _, (x0, y0), (x1, y1), _ in spots.MOCK_BOXES:
        assert np.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1)) >= R + 0.03 - 0.015


def test_the_picture_and_the_ring():
    v = view()
    assert v.image.shape == (500, 800, 3) and v.image.dtype == np.uint8
    assert (v.image != table_view.BACKGROUND).any(axis=2).mean() > 0.3  # the table fills it
    ringed = table_view.with_ring(v, v.spot["x"], v.spot["y"], R)
    yellow = (ringed == table_view.RING).all(axis=2)
    assert yellow.sum() > 200 and not (v.image == table_view.RING).all(axis=2).any()
    ((u, w),), _ = table_view.project(v, [[v.spot["x"], v.spot["y"], v.spot["z"]]])
    rows, cols = np.nonzero(yellow)
    assert cols.min() < u < cols.max() and rows.min() < w < rows.max()  # round the spot


def test_the_hand_over_the_table_is_not_an_obstacle():
    blocked = view(exclude=())
    cup = spots.MOCK_BOXES[0]
    free = view(exclude=[((cup[1][0] + cup[2][0]) / 2, (cup[1][1] + cup[2][1]) / 2, 0.15)])
    assert free.free.sum() > blocked.free.sum()


def test_no_table_mask_or_a_tilted_table_is_said():
    assert "too little" in view(spots.synthetic_scene(labels=False)).problem
    sc = spots.synthetic_scene()
    tilt = np.eye(4)
    tilt[:3, :3] = [[np.cos(0.1), 0, np.sin(0.1)], [0, 1, 0], [-np.sin(0.1), 0, np.cos(0.1)]]
    tilted = spots.Scene(sc.depth_m, sc.K, tilt @ sc.T, sc.labels, sc.objects)
    v = view(tilted, max_tilt_deg=3.0)
    assert "tilted" in v.problem and v.image is None and v.spot is None


def test_colour_images_come_back_rgb():
    rgb = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    for enc, data in (("rgb8", rgb), ("bgr8", rgb[:, :, ::-1])):
        msg = NS(encoding=enc, height=2, width=3, step=9, data=np.ascontiguousarray(data).tobytes())
        np.testing.assert_array_equal(table_view.rgb_array(msg), rgb)


def test_table_box_is_the_seen_top_as_a_turned_rectangle():
    rng = np.random.default_rng(0)
    yaw = np.radians(20.0)
    uv = rng.uniform([-0.4, -0.3], [0.4, 0.3], size=(4000, 2))  # an 0.8 x 0.6 m top, turned 20 deg, centred (0.9, -0.2)
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = uv @ R.T + [0.9, -0.2]
    box = table_view.table_box(np.c_[xy, np.full(len(xy), 0.18)], 0.18, depth=0.3)
    assert box["name"] == "table" and box["rpy_deg"][2] == pytest.approx(20.0, abs=1.0)
    np.testing.assert_allclose(box["position"], [0.9, -0.2, 0.18 - 0.15], atol=0.01)
    np.testing.assert_allclose(sorted(box["dims"][:2]), [0.6, 0.8], atol=0.02)  # 0.5th-99.5th percentiles
    assert box["dims"][2] == pytest.approx(0.3)


def test_table_box_falls_back_to_a_square_round_the_spot():
    box = table_view.table_box(None, 0.2, around=[0.8, 0.1], fallback_m=0.6)
    np.testing.assert_allclose(box["position"], [0.8, 0.1, 0.2 - 0.15])
    np.testing.assert_allclose(box["dims"], [0.6, 0.6, 0.3])
    assert table_view.table_box(np.zeros((10, 3)), 0.2) is None  # too few points, nowhere to fall back to
