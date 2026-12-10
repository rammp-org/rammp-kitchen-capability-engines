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


def _raised(scene, dh, where):
    """`scene` with the table's depth points where `where(points, range)` moved `dh` up (along their camera rays)."""
    pts, idx = spots.cloud(scene.depth_m, scene.K, scene.T)
    eye = scene.T[:3, 3]
    rng = np.linalg.norm(pts - eye, axis=1)
    on_table = (scene.labels.ravel()[idx] == 1) & where(pts, rng)
    d = scene.depth_m.ravel().copy()
    dirs = (pts - eye) / d[idx][:, None]  # base frame, per unit of camera z
    d[idx[on_table]] += dh / dirs[on_table, 2]
    out = spots.Scene(d.reshape(scene.depth_m.shape), scene.K, scene.T, scene.labels, scene.objects)
    out.rgb = getattr(scene, "rgb", None)
    return out


def test_depth_bands_far_from_the_camera_are_table_not_obstacles():
    """The scene camera's depth on a bare table bands by +-3 cm at 1 m (seen from the chair): bands 2.5 cm high more
    than 1 m from the camera are within the range's tolerance (as odom3d's table_clear has it), so they are table, not
    obstacles; a fixed 1.5 cm called them obstacles. The cup is still an obstacle."""
    clean = view()
    bands = _raised(spots.synthetic_scene(), 0.025, lambda p, r: (r > 1.0) & (np.floor(p[:, 0] / 0.05) % 3 == 0))
    v = view(bands)
    assert v.free.sum() >= 0.9 * clean.free.sum()
    _, (x0, y0), (x1, y1), _ = spots.MOCK_BOXES[0]
    ii, jj = np.nonzero(v.free)
    xs, ys = v.lo[0] + (ii + 0.5) * v.cell, v.lo[1] + (jj + 0.5) * v.cell
    gap = np.hypot(
        np.maximum.reduce([x0 - xs, np.zeros_like(xs), xs - x1]),
        np.maximum.reduce([y0 - ys, np.zeros_like(ys), ys - y1]),
    )
    assert gap.min() >= R + 0.03 - 0.015  # nothing free within the footprint and clearance of the cup
    assert table_view.range_tol(0.5) == pytest.approx(0.012) and table_view.range_tol(3.0) == pytest.approx(0.05)


def test_a_patch_of_the_table_without_depth_is_still_table():
    """No depth on a patch inside the table (the depth drops out, or the shadow behind something): it is enclosed by
    the table, so it is table, and the container can go across it."""
    sc = spots.synthetic_scene()
    v0 = view(sc)
    x, y = v0.spot["x"], v0.spot["y"]
    pts, idx = spots.cloud(sc.depth_m, sc.K, sc.T)
    hole = idx[(np.abs(pts[:, 0] - x) < 0.08) & (np.abs(pts[:, 1] - y) < 0.08)]
    d = sc.depth_m.ravel().copy()
    d[hole] = 0.0
    holed = spots.Scene(d.reshape(sc.depth_m.shape), sc.K, sc.T, sc.labels, sc.objects)
    v = view(holed)
    ij = np.floor((np.array([x, y]) - v.lo) / v.cell).astype(int)
    assert v.table[ij[0], ij[1]] and v.free[ij[0], ij[1]]


def _feasible_beyond(x_min, greedy):
    """A reach check for fuse: plans where x > x_min; greedy: nothing checked after the first that plans."""

    def check(xs, ys, zs):
        out = []
        for x in xs:
            if greedy and any(a and a[0] for a in out):
                out.append(None)
            else:
                out.append((bool(x > x_min), "" if x > x_min else "the descent can't reach"))
        return out

    return check


def test_the_greedy_reach_filter_offers_the_nearest_spot_that_plans_and_places_exactly_there():
    v0 = view()
    v = view(feasible=_feasible_beyond(0.80, True), feasible_greedy=True, feasible_radius=0.015)
    assert not v.problem and len(v.ok_spots) == 1
    x, y = v.ok_spots[0]
    assert x > 0.80 and (v.spot["x"], v.spot["y"]) == pytest.approx((x, y), abs=1e-3)
    checked = [c for c in v.checked if c[2] is not None]
    assert checked[-1][2] is True and all(c[2] is False for c in checked[:-1])  # stopped at the first that plans
    for cx, cy, _, _ in checked[:-1]:  # the ones before it are nearer the arm
        assert np.hypot(cx, cy) <= np.hypot(x, y) + 1e-9
    assert v.free.sum() < 0.05 * v0.free.sum()  # the green is that spot
    spot, why = table_view.tapped(v, _tap(v, x + 0.04, y + 0.03))  # a tap near it: exactly it
    assert not why and (spot["x"], spot["y"]) == pytest.approx((x, y), abs=1e-3)
    spot, why = table_view.tapped(v, _tap(v, x - 0.25, y))
    assert spot is None and "green spot" in why


def test_a_free_preferred_spot_is_checked_first_and_offered_exactly():
    v0 = view()
    ii, jj = np.nonzero(v0.free)
    k = len(ii) // 3  # a free cell, not the one nearest the arm
    px, py = v0.lo[0] + (ii[k] + 0.3) * v0.cell, v0.lo[1] + (jj[k] + 0.6) * v0.cell
    v = view(
        feasible=_feasible_beyond(0.0, True), feasible_greedy=True, feasible_radius=0.015, feasible_prefer=(px, py)
    )
    assert v.checked[0][:3] == (pytest.approx(px), pytest.approx(py), True)
    assert (v.spot["x"], v.spot["y"]) == pytest.approx((px, py), abs=1e-3)


def test_a_preferred_spot_that_is_not_free_starts_the_search_nearest_it():
    v0 = view()
    far = (0.95, -0.30)  # off the green: the free spots nearest it are checked first
    v = view(feasible=_feasible_beyond(0.0, True), feasible_greedy=True, feasible_radius=0.015, feasible_prefer=far)
    x, y = v.ok_spots[0]
    ii, jj = np.nonzero(v0.free)
    d = np.hypot(v0.lo[0] + (ii + 0.5) * v0.cell - far[0], v0.lo[1] + (jj + 0.5) * v0.cell - far[1])
    assert np.hypot(x - far[0], y - far[1]) == pytest.approx(d.min(), abs=1e-6)  # the free cell nearest it, first
    near_arm = view(feasible=_feasible_beyond(0.0, True), feasible_greedy=True, feasible_radius=0.015).ok_spots[0]
    assert np.hypot(x - far[0], y - far[1]) < np.hypot(near_arm[0] - far[0], near_arm[1] - far[1])


def test_the_greedy_filter_tries_the_spots_away_from_the_microwave_first():
    v0 = view()
    near_arm = view(feasible=_feasible_beyond(0.0, True), feasible_greedy=True, feasible_radius=0.015).ok_spots[0]
    mw = np.array([[near_arm[0] + dx, near_arm[1] + dy] for dx in (-0.1, 0.0, 0.1) for dy in (-0.1, 0.0, 0.1)])
    v = view(feasible=_feasible_beyond(0.0, True), feasible_greedy=True, feasible_radius=0.015, feasible_avoid=mw)
    x, y = v.ok_spots[0]
    gap = np.hypot(mw[:, 0] - x, mw[:, 1] - y).min() - R
    assert gap >= 0.15 and v.checked[0][2] is True  # the first one checked leaves the gap, and it planned
    ii, jj = np.nonzero(v0.free)  # of the free cells that leave the gap, it is about the nearest the arm
    cx, cy = v0.lo[0] + (ii + 0.5) * v0.cell, v0.lo[1] + (jj + 0.5) * v0.cell
    ok = np.array([np.hypot(mw[:, 0] - a, mw[:, 1] - b).min() - R >= 0.15 for a, b in zip(cx, cy, strict=True)])
    assert np.hypot(x, y) <= np.hypot(cx[ok], cy[ok]).min() + 0.1


def test_the_spread_reach_filter_keeps_only_the_green_near_checks_that_plan():
    v0 = view()
    v = view(feasible=_feasible_beyond(0.85, False), feasible_radius=0.08)
    ii, jj = np.nonzero(v.free)
    assert len(ii) and (v.lo[0] + (ii + 0.5) * v.cell).min() > 0.85 - 0.08 - 0.01
    assert 0 < v.free.sum() < v0.free.sum()


def test_no_spot_that_plans_is_said():
    v = view(feasible=lambda xs, ys, zs: [(False, "past a joint limit")] * len(xs), feasible_greedy=True)
    assert v.spot is None and "can't put the container down" in v.problem


def test_scene_boxes_the_table_and_each_object_on_it():
    """place_mug's cuRobo world: the table's seen cells as one slab under its top, each blob of obstacle cells a box
    from the table up to its highest point."""
    from types import SimpleNamespace

    from place_container import table_view as tv

    table = np.zeros((40, 60), bool)
    table[5:35, 5:55] = True
    obstacles = np.zeros_like(table)
    obstacles[10:14, 10:14] = True  # a cup, 4 x 4 cells
    top = np.where(obstacles, 0.12, 0.0)
    view = SimpleNamespace(
        plane=(0.0, 0.0, 0.70), table=table, obstacles=obstacles, obstacle_top=top, lo=(0.5, -0.3), cell=0.01
    )
    boxes = tv.scene_boxes(view)
    assert [b["name"] for b in boxes] == ["table", "on_table_0"]
    t, cup = boxes
    assert t["position"][2] + t["dims"][2] / 2 == pytest.approx(0.70 - 0.005)  # its top just under the plane
    assert t["dims"][:2] == pytest.approx([0.30, 0.50])
    assert cup["dims"] == pytest.approx([0.04, 0.04, 0.12])
    assert cup["position"] == pytest.approx([0.5 + 0.12, -0.3 + 0.12, 0.70 + 0.06])


def test_scene_boxes_none_without_a_table():
    from types import SimpleNamespace

    from place_container import table_view as tv

    assert tv.scene_boxes(SimpleNamespace(plane=None)) == []
