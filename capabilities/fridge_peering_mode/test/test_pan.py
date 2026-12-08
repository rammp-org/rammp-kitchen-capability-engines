"""pan.py: the digital pan's still choice, crop and the scan's overview standoffs."""

import math

import numpy as np
from fridge_peering_mode import pan
from fridge_peering_mode.items import Item, from_front

N, A, UP = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
FRONT = dict(
    origin=np.array([0.8, 0.0, 0.3]),
    R=np.column_stack([-A, -UP, N]),
    normal=N,
    width=0.45,
    height=0.5,
    depth=0.37,
)
W, H = 640, 400
# the wrist camera: HFOV 77.5 deg, VFOV 53.3 deg
FX = (W / 2) / math.tan(math.radians(77.5) / 2)
FY = (H / 2) / math.tan(math.radians(53.3) / 2)
K = np.array([[FX, 0, W / 2], [0, FY, H / 2], [0, 0, 1]])
R_S_CAM = np.column_stack([-A, -UP, N])


def still_at(p):
    T_S_cam = np.eye(4)
    T_S_cam[:3, :3], T_S_cam[:3, 3] = R_S_CAM, p
    return pan.Still(None, np.linalg.inv(T_S_cam), K, W, H)


def item(iid, lateral, bottom, size=(0.06, 0.06, 0.1), depth=0.15):
    h = bottom + size[2] / 2
    c = from_front(FRONT, (depth + size[0] / 2, lateral, h))
    return Item(
        iid, iid.rsplit("_", 1)[0], 0.8, tuple(c), size, depth, lateral, h, bottom, (0, 0, 1, 1), 0
    )


TOP = [item("food_1", 0.12, 0.05), item("can_1", 0.0, 0.05), item("food_2", -0.12, 0.05)]
BOTTOM = [item("cup_1", 0.05, -0.2)]
OVERVIEW = still_at(np.array([0.8 - 0.45, 0.0, 0.3]))  # 0.45 m in front of the front plane


def test_the_overview_sees_both_shelves_whole():
    for row in (TOP, BOTTOM):
        for b in pan.boxes_on(OVERVIEW, row, FRONT).values():
            assert b is not None and b[0] >= 0 and b[1] >= 0 and b[2] <= W and b[3] <= H


def test_best_still_is_the_one_with_the_row_whole():
    high = still_at(np.array([0.6, 0.0, 0.35]))  # close, at the top shelf: the cup is out of it
    low = still_at(np.array([0.6, 0.0, 0.1]))
    assert pan.best([high, low], BOTTOM, FRONT) == 1
    assert pan.best([high, low], TOP, FRONT) == 0
    assert pan.best([], TOP, FRONT) is None


def test_crop_keeps_the_aspect_and_contains_the_row_and_selection():
    boxes = pan.boxes_on(OVERVIEW, TOP, FRONT)
    for sel in TOP:
        c = pan.crop(list(boxes.values()), boxes[sel.item_id], W, H, max_zoom=3.0, margin=0.05)
        assert c is not None
        x0, y0, x1, y1 = c
        assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
        assert abs((y1 - y0) / (x1 - x0) - H / W) < 0.02
        sb = boxes[sel.item_id]
        assert x0 <= sb[0] and sb[2] <= x1 and y0 <= sb[1] and sb[3] <= y1


def test_crop_moves_with_the_selection():
    boxes = pan.boxes_on(OVERVIEW, TOP, FRONT)
    row = list(boxes.values())
    # left as seen from the robot is +lateral: food_1 is on the image's left
    left = pan.crop(row, boxes["food_1"], W, H, 4.0, 0.0)
    right = pan.crop(row, boxes["food_2"], W, H, 4.0, 0.0)
    assert left[0] <= right[0]


def test_crop_is_at_most_max_zoom():
    one = pan.boxes_on(OVERVIEW, BOTTOM, FRONT)["cup_1"]
    x0, _, x1, _ = pan.crop([one], one, W, H, max_zoom=2.0, margin=0.0)
    assert x1 - x0 >= W / 2 - 1
    x0, _, x1, _ = pan.crop([one], one, W, H, max_zoom=4.0, margin=0.0)
    assert W / 4 - 1 <= x1 - x0 < W / 2


def test_a_row_wider_than_the_image_shows_it_whole():
    wide = [(-50, 100, 200, 200), (500, 100, 700, 200)]
    assert pan.crop(wide, wide[0], W, H, 3.0, 0.05) is None
    assert pan.crop([], None, W, H, 3.0, 0.05) is None


def test_overview_standoffs_fit_the_face():
    hfov, vfov = math.radians(77.5), math.radians(53.3)
    # 0.5 m tall: needs 0.25 / tan(26.65 deg) = 0.50 m to the items, 0.05 m behind the plane
    got = pan.overview_standoffs(FRONT, hfov, vfov, 0.05, [0.3, 0.4, 0.45, 0.5, 0.6])
    assert got == [0.45, 0.5, 0.6]
    tall = dict(FRONT, height=1.6)
    assert pan.overview_standoffs(tall, hfov, vfov, 0.05, [0.3, 0.4, 0.45, 0.5, 0.6]) == []
