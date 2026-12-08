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


def test_the_taken_part_of_the_top_is_table_where_the_container_cannot_go():
    sc = spots.synthetic_scene(boxes=())
    bare = view(sc)
    x, y = bare.spot["x"], bare.spot["y"]
    # odom3d's table_clear calls a patch of the bare top taken (a tracked object's box, something too flat for the
    # depth): mask 2, the rest (mask 1) clear
    pts, idx = spots.cloud(sc.depth_m, sc.K, sc.T)
    patch = idx[(np.hypot(pts[:, 0] - x, pts[:, 1] - y) < 0.10) & (sc.labels.ravel()[idx] == 1)]
    labels = sc.labels.copy()
    labels.ravel()[patch] = 2
    v = view(spots.Scene(sc.depth_m, sc.K, sc.T, labels, [(spots.TABLE_CLASS, 1), (spots.TAKEN_CLASS, 2)]))
    assert v.table.sum() == bare.table.sum()  # still table: not an edge, and in the plane's fit

    def from_patch(free):  # the free cells' distance from the patch's middle
        a, b = np.nonzero(free)
        return np.hypot(v.lo[0] + (a + 0.5) * v.cell - x, v.lo[1] + (b + 0.5) * v.cell - y)

    assert from_patch(bare.free).min() < 0.01  # free there on the bare table
    assert from_patch(v.free).min() >= 0.10 + R + 0.03 - 0.015  # now the footprint and the clearance from the patch


def _tap(v, x, y, size=(800, 500), stream=table_view.OVERLAY_STREAM):
    """The image_tapped event of a tap on the table point (x, y) of `v`'s picture streamed at `size`."""
    ((u, w),), _ = table_view.project(v, [[x, y, float(spots.plane_z(v.plane, x, y))]])
    return {
        "type": "image_tapped",
        "stream_id": stream,
        "tap_point": [u * size[0] / v.size[0], w * size[1] / v.size[1]],
        "image_size": list(size),
    }


def _free_far_from_spot(v, min_m=0.12):
    ii, jj = np.nonzero(v.free)
    xs, ys = v.lo[0] + (ii + 0.5) * v.cell, v.lo[1] + (jj + 0.5) * v.cell
    k = int(np.argmax(np.hypot(xs - v.spot["x"], ys - v.spot["y"])))
    assert np.hypot(xs[k] - v.spot["x"], ys[k] - v.spot["y"]) > min_m
    return float(xs[k]), float(ys[k])


def test_a_tap_on_the_picture_is_the_table_point_under_it():
    """A tap on a green part of the picture (any streamed size) is the spot there, to within a grid cell."""
    v = view()
    x, y = _free_far_from_spot(v)
    for size in ((800, 500), (640, 400), (1280, 800)):
        spot, why = table_view.tapped(v, _tap(v, x, y, size))
        assert not why and np.hypot(spot["x"] - x, spot["y"] - y) <= v.cell
        assert spot["z"] == pytest.approx(spots.MOCK_TABLE["z"], abs=0.002)


def test_a_tap_just_off_the_green_snaps_to_where_the_container_fits():
    v = view()
    x, y = _free_far_from_spot(v)
    ii, jj = np.nonzero(v.free)
    # a point 2 cm outside the free area, along the direction away from the free cells' middle
    mid = np.array([v.lo[0] + (ii.mean() + 0.5) * v.cell, v.lo[1] + (jj.mean() + 0.5) * v.cell])
    d = (np.array([x, y]) - mid) / np.linalg.norm(np.array([x, y]) - mid)
    p = np.array([x, y])
    while True:  # walk out to the first point not on a free cell, then 1.5 cm further
        ij = np.floor((p - v.lo) / v.cell).astype(int)
        if not v.free[ij[0], ij[1]]:
            break
        p = p + d * 0.005
    p = p + d * 0.015
    spot, why = table_view.tapped(v, _tap(v, *p))
    assert not why and np.hypot(spot["x"] - p[0], spot["y"] - p[1]) <= table_view.TAP_SNAP_M
    ij = np.floor((np.array([spot["x"], spot["y"]]) - v.lo) / v.cell).astype(int)
    assert v.free[ij[0], ij[1]]


def test_a_tap_where_the_container_does_not_fit_or_off_the_table_is_said():
    v = view()
    _, (x0, y0), (x1, y1), _ = spots.MOCK_BOXES[0]  # on top of an object on the table
    spot, why = table_view.tapped(v, _tap(v, (x0 + x1) / 2, (y0 + y1) / 2))
    assert spot is None and "doesn't fit" in why
    corner = {
        "type": "image_tapped",
        "stream_id": table_view.OVERLAY_STREAM,
        "tap_point": [2.0, 2.0],
        "image_size": [800, 500],
    }
    spot, why = table_view.tapped(v, corner)  # the picture's corner: above the horizon or past the table
    assert spot is None and ("isn't on the table" in why or "doesn't fit" in why)
    spot, why = table_view.tapped(v, {**corner, "stream_id": "camera/wrist/color"})
    assert spot is None and "doesn't read" in why
    spot, why = table_view.tapped(v, {"type": "image_tapped", "stream_id": table_view.OVERLAY_STREAM})
    assert spot is None and "without a point" in why


def test_a_tap_on_the_scene_cameras_image_is_the_table_point_under_it():
    """With the overlay switched to the scene camera, the tap is in that camera's pixels."""
    sc = spots.synthetic_scene()
    v = view(sc)
    x, y = _free_far_from_spot(v)
    p = np.array([x, y, float(spots.plane_z(v.plane, x, y)), 1.0])
    q = np.linalg.inv(sc.T) @ p
    u, w = sc.K[0, 0] * q[0] / q[2] + sc.K[0, 2], sc.K[1, 1] * q[1] / q[2] + sc.K[1, 2]
    h_img, w_img = sc.depth_m.shape
    event = {
        "type": "image_tapped",
        "stream_id": table_view.SCENE_STREAM,
        "tap_point": [u / 2, w / 2],
        "image_size": [w_img / 2, h_img / 2],
    }  # streamed at half size
    spot, why = table_view.tapped(v, event)
    assert not why and np.hypot(spot["x"] - x, spot["y"] - y) <= v.cell
