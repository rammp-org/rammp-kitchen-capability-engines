"""items.py: masks + depth -> items in 3D, the door-bin filter, merging, projection."""

import numpy as np
import pytest
from fridge_peering_mode import items as it

# The twin's nominal front, simplified: arm_mount x forward (into the fridge), y left, z up.
ORIGIN = np.array([0.8, 0.0, 0.3])
N, A, UP = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
# FrontTracker's R: columns x right (-a), y down, z = n
FRONT = dict(
    origin=ORIGIN, R=np.column_stack([-A, -UP, N]), normal=N, width=0.45, height=0.83, depth=0.37
)
K = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
CAM_P = np.array([0.5, 0.0, 0.3])  # level, looking into the fridge, 0.3 m in front of it
R_S_CAM = np.column_stack([-A, -UP, N])


def T(R, p):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, p
    return out


T_S_CAM = T(R_S_CAM, CAM_P)


def flat_patch(u0, v0, u1, v1, z, shape=(480, 640)):
    """A depth image with a fronto-parallel patch at z (m) over a pixel rectangle, and its mask."""
    depth = np.zeros(shape)
    mask = np.zeros(shape, dtype=np.uint16)
    depth[v0:v1, u0:u1] = z
    mask[v0:v1, u0:u1] = 1
    return depth, mask


def test_front_round_trip():
    p = np.array([0.95, 0.1, 0.2])
    q = it.to_front(FRONT, p)
    assert np.allclose(q, [0.15, 0.1, -0.1])
    assert np.allclose(it.from_front(FRONT, q), p)


def test_item_from_a_patch():
    # a patch 0.45 m from the camera: 0.15 m inside the front plane; 40 px = 4.5 cm at that range
    depth, mask = flat_patch(300, 200, 340, 280, 0.45)
    items, notes = it.items_from_masks(
        mask,
        [(1, "cup", 0.9, (300, 200, 340, 280))],
        depth,
        K,
        T_S_CAM,
        FRONT,
        erode_px=0,
        z_range=(0.1, 1.2),
        stamp_ns=7,
    )
    assert not notes and len(items) == 1
    item = items[0]
    assert item.cls == "cup" and item.stamp_ns == 7
    assert item.depth == pytest.approx(0.15, abs=1e-3)
    w = 40 / 400 * 0.45
    assert item.size[1] == pytest.approx(w * 0.9, rel=0.1)  # the 5..95 percentile extent
    assert item.size[0] == pytest.approx(item.size[1])  # depth guessed from the width
    # centred on the optical axis: lateral ~ +2.5 px worth (cx 320 vs patch centre 319.5)
    assert abs(item.lateral) < 0.005
    # pixel rows 200..279 -> height: row 240 is the camera's height (0)
    assert item.bottom == pytest.approx(-(279 - 240) / 400 * 0.45, abs=0.01)
    assert np.allclose(
        item.center, it.from_front(FRONT, [0.15 + item.size[0] / 2, item.lateral, item.height])
    )


def test_mask_ids_and_too_few_points():
    depth, mask = flat_patch(300, 200, 340, 280, 0.45)
    items, notes = it.items_from_masks(
        mask,
        [(0, "can", 0.5, (0, 0, 1, 1)), (2, "cup", 0.5, (0, 0, 1, 1))],
        depth,
        K,
        T_S_CAM,
        FRONT,
        erode_px=0,
        z_range=(0.1, 1.2),
        stamp_ns=0,
    )
    assert items == [] and len(notes) == 1  # mask 2 has no pixels: covered (drop_covered)


def test_mask_at_another_resolution_is_resampled():
    depth, mask = flat_patch(300, 200, 340, 280, 0.45)
    small = mask[::2, ::2]
    items, _ = it.items_from_masks(
        small,
        [(1, "can", 0.5, (0, 0, 1, 1))],
        depth,
        K,
        T_S_CAM,
        FRONT,
        erode_px=1,
        z_range=(0.1, 1.2),
        stamp_ns=0,
    )
    assert len(items) == 1


def test_background_through_the_edges_is_dropped():
    depth, mask = flat_patch(300, 200, 340, 280, 0.45)
    depth[200:280, 300:303] = 0.8  # the back wall through the mask's left edge
    items, _ = it.items_from_masks(
        mask,
        [(1, "cup", 0.9, (0, 0, 1, 1))],
        depth,
        K,
        T_S_CAM,
        FRONT,
        erode_px=0,
        z_range=(0.1, 1.2),
        stamp_ns=0,
    )
    assert items[0].depth == pytest.approx(0.15, abs=1e-3)
    assert items[0].size[0] < 0.08


def make(cls="cup", score=0.8, q=(0.15, 0.0, 0.0), size=(0.06, 0.06, 0.1), item_id=""):
    d, lat, h = q
    c = it.from_front(FRONT, (d + size[0] / 2, lat, h))
    return it.Item(item_id, cls, score, tuple(c), size, d, lat, h, h - size[2] / 2, (0, 0, 1, 1), 0)


def test_in_fridge_drops_door_bins_and_the_outside():
    assert it.in_fridge(make(q=(0.1, 0, 0)), FRONT, 0.0, 0.03) == ""
    assert "door" in it.in_fridge(make(q=(-0.05, 0, 0)), FRONT, 0.0, 0.03)
    assert "door" in it.in_fridge(make(q=(0.01, 0, 0)), FRONT, 0.02, 0.03)
    assert "beside" in it.in_fridge(make(q=(0.1, 0.3, 0)), FRONT, 0.0, 0.03)
    assert it.in_fridge(make(q=(0.1, 0.24, 0)), FRONT, 0.0, 0.03) == ""
    assert "above" in it.in_fridge(make(q=(0.1, 0, 0.5)), FRONT, 0.0, 0.03)


def test_merge_keeps_the_higher_score():
    a, b = make("cup", 0.6), make("can", 0.9, q=(0.16, 0.01, 0.0))
    far = make("cup", 0.5, q=(0.15, 0.2, 0.0))
    out = it.merge([a, b, far], 0.05)
    assert [o.cls for o in out] == ["can", "cup"] and out[1].lateral == pytest.approx(0.2)


def test_cut_by_edge():
    assert not it.cut_by_edge((10, 10, 300, 170), 320, 180)
    assert it.cut_by_edge((116, 163, 158, 180), 320, 180)  # a cup's top over the image's bottom
    assert it.cut_by_edge((0, 50, 40, 90), 320, 180)
    assert it.cut_by_edge((280, 50, 319, 90), 320, 180)


def test_part_of():
    # the offline check's cup: 13 cm tall, its top seen from above the shelf placed 6 cm up and 1 cm
    # out (more than item_merge_m): part of the cup seen whole, not of its neighbour 14 cm across
    cup = make(q=(0.16, 0.0, -0.135), size=(0.08, 0.08, 0.13))
    top = make(q=(0.17, 0.0, -0.075), size=(0.08, 0.08, 0.01))
    beside = make(q=(0.16, 0.14, -0.135), size=(0.08, 0.08, 0.13))
    assert np.linalg.norm(np.subtract(top.center, cup.center)) > 0.05
    assert it.part_of(top, cup) and not it.part_of(top, beside)
    assert not it.part_of(make(q=(0.16, 0.0, 0.1)), cup)  # the shelf above


def test_assign_ids():
    out = it.assign_ids(
        [make("food container"), make("cup"), make("food container")], taken={"cup_1"}
    )
    assert [o.item_id for o in out] == ["food_container_1", "cup_2", "food_container_2"]


def test_missing():
    a, b = make(item_id="a"), make(q=(0.15, 0.2, 0), item_id="b")
    seen = [make(q=(0.16, 0.01, 0.0))]
    assert it.missing([a, b], seen, 0.05) == ["b"]
    assert it.missing([a, b], [], 0.05) == ["a", "b"]


def test_project_box_round_trip():
    depth, mask = flat_patch(300, 200, 340, 280, 0.45)
    (item,), _ = it.items_from_masks(
        mask,
        [(1, "cup", 0.9, (300, 200, 340, 280))],
        depth,
        K,
        T_S_CAM,
        FRONT,
        erode_px=0,
        z_range=(0.1, 1.2),
        stamp_ns=0,
    )
    x0, y0, x1, y1 = it.project_box(item, FRONT, np.linalg.inv(T_S_CAM), K)
    # the face projects onto the patch; the box's back face is smaller, inside it
    assert x0 == pytest.approx(302, abs=3) and x1 == pytest.approx(338, abs=3)
    assert y0 == pytest.approx(204, abs=4) and y1 == pytest.approx(276, abs=4)


def test_project_box_behind_the_camera():
    item = make(q=(0.15, 0, 0))
    behind = T(R_S_CAM, [1.5, 0.0, 0.3])
    assert it.project_box(item, FRONT, np.linalg.inv(behind), K) is None


def test_to_dict_is_plain():
    d = make(item_id="cup_1").to_dict()
    assert d["item_id"] == "cup_1" and isinstance(d["center"], list)
    assert all(isinstance(v, float) for v in d["size"])


def test_median_depth_over_valid_pixels():
    a = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, np.nan]])
    b = np.array([[3.0, 0.0, 2.2], [5.0, 0.0, 1.0]])
    c = np.array([[2.0, 4.0, 2.1], [0.0, 0.0, 1.0]])
    got = it.median_depth([a, b, c])
    assert np.allclose(got, [[2.0, 4.0, 2.1], [5.0, 0.0, 1.0]])
    assert it.median_depth([a]) is a


def test_a_can_is_its_nominal_size_its_axis_a_radius_behind_its_face():
    """item_can_diameter_m / item_can_min_height_m: a can's mask, eroded and grazed at its edges,
    reads it narrower and shorter (chair 12-08: 4.8 cm wide, 9.5 cm tall for a 66 mm x 12.2 cm
    can); it is 66 mm wide and deep and at least 11.5 cm tall above its measured bottom."""
    depth, mask = flat_patch(300, 200, 340, 280, 0.45)  # 4.5 cm wide, 9 cm tall
    kw = dict(erode_px=0, z_range=(0.1, 1.2), stamp_ns=7)
    obj = [(1, "can", 0.9, (300, 200, 340, 280))]
    (raw,), _ = it.items_from_masks(mask, obj, depth, K, T_S_CAM, FRONT, **kw)
    (can,), _ = it.items_from_masks(
        mask, obj, depth, K, T_S_CAM, FRONT, nominal={"can": (0.066, 0.115)}, **kw
    )
    assert raw.size[1] < 0.05 and raw.size[2] < 0.10
    assert can.size == pytest.approx((0.066, 0.066, 0.115))
    assert can.depth == pytest.approx(raw.depth) and can.bottom == pytest.approx(raw.bottom)
    assert can.height == pytest.approx(can.bottom + 0.115 / 2)
    assert it.to_front(FRONT, np.asarray(can.center))[0] == pytest.approx(can.depth + 0.033)
    # a cup keeps what was measured
    (cup,), _ = it.items_from_masks(
        mask, [(1, "cup", 0.9, obj[0][3])], depth, K, T_S_CAM, FRONT,
        nominal={"can": (0.066, 0.115)}, **kw,
    )  # fmt: skip
    assert cup.size == pytest.approx(raw.size)


def test_the_back_wall_is_the_deepest_dense_surface_not_the_points_seen_past_it():
    """The look-at's wrist depth: the back wall 0.33 m in, a can in front of it (its mask left
    out), a few pixels seen 15 cm past the wall (a gap): the wall's face, on its near side."""
    depth = np.full((480, 640), 0.30 + 0.33)
    labels = np.zeros((480, 640), dtype=np.uint16)
    depth[200:280, 300:340], labels[200:280, 300:340] = 0.45, 1  # the can
    rng = np.random.default_rng(0)
    depth += rng.normal(0.0, 0.003, depth.shape)
    depth[100:104, 100:500] = 0.30 + 0.48  # a gap: 1600 px, under 2 % of what is kept
    wall, n, why = it.back_wall_depth(depth, labels, K, T_S_CAM, FRONT)
    assert not why and n > 1000
    assert 0.32 < wall < 0.33  # the near side of the 3 mm noise
    # nothing inside the opening: not measured
    wall, n, why = it.back_wall_depth(np.zeros((480, 640)), None, K, T_S_CAM, FRONT)
    assert wall is None and why
