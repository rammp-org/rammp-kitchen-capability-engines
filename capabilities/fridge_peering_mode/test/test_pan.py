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


# ------------------------------------------------------------------ pan_live: the live frame


def turned(still, deg, p=None):
    """`still`'s camera turned `deg` about the up axis through its centre (+: toward +a, the left
    as seen from the robot), optionally moved to `p`: T_cam_S."""
    T_S_cam = np.linalg.inv(still.T_cam_S)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    T_S_cam[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ T_S_cam[:3, :3]
    if p is not None:
        T_S_cam[:3, 3] = p
    return np.linalg.inv(T_S_cam)


def live(T, sel="can_1", still=OVERVIEW, items=TOP):
    return pan.live_view(still, items, sel, FRONT, T, K, W, H, 2.0, 0.05)


def test_live_at_the_scan_pose_matches_the_scan_boxes_and_crop():
    on_still = pan.boxes_on(OVERVIEW, TOP, FRONT)
    want_crop = pan.crop(list(on_still.values()), on_still["can_1"], W, H, 2.0, 0.05)
    # TF's pose for the frame 1 mm and 0.1 deg off the scan's (joint noise): within 2 px
    T = turned(OVERVIEW, 0.1, np.linalg.inv(OVERVIEW.T_cam_S)[:3, 3] + [0.0, 0.001, 0.0])
    view = live(T)
    assert not view.why
    for iid, b in on_still.items():
        assert np.max(np.abs(np.subtract(view.boxes[iid], b))) < 2.0
    assert np.max(np.abs(np.subtract(view.crop, want_crop))) <= 2.0
    exact = live(OVERVIEW.T_cam_S)
    assert exact.boxes == on_still and exact.crop == want_crop


def test_a_4_deg_twitch_toward_an_item_moves_its_box_toward_the_centre():
    before = live(OVERVIEW.T_cam_S, "food_1")
    after = live(turned(OVERVIEW, 4.0), "food_1")  # food_1 is on the left: the camera turns left
    assert not after.why
    shift = (after.boxes["food_1"][0] + after.boxes["food_1"][2]) / 2 - (
        before.boxes["food_1"][0] + before.boxes["food_1"][2]
    ) / 2
    # the image moves right by about fx tan(4 deg) (the item at the left, a little more)
    assert 0.9 * FX * math.tan(math.radians(4.0)) < shift < 1.3 * FX * math.tan(math.radians(4.0))
    for iid in ("can_1", "food_2"):  # every box shifts the same way
        assert after.boxes[iid][0] > before.boxes[iid][0]
    # the crop is made on the live boxes: it moves with them, still on food_1
    assert after.crop[0] > before.crop[0]
    sb = after.boxes["food_1"]
    assert after.crop[0] <= sb[0] and sb[2] <= after.crop[2]
    # turned the other way the boxes go left
    assert live(turned(OVERVIEW, -4.0), "food_1").boxes["food_1"][0] < before.boxes["food_1"][0]


def test_a_box_leaving_the_live_frame_is_refused():
    view = live(turned(OVERVIEW, -30.0), "food_1")  # turned right: food_1 leaves on the left
    assert view.crop is None and "food_1" in view.why
    # an item the scan image did not show whole either is not a reason
    close = still_at(np.array([0.6, 0.0, 0.35]))  # the cup is out of it already
    assert not pan.live_view(close, BOTTOM, "cup_1", FRONT, close.T_cam_S, K, W, H, 2.0, 0.05).why


def test_the_live_crop_follows_smoothly_without_jitter():
    f, full = pan.CropFollow(tau=0.08, deadband=2.0), (0, 0, W, H)
    a = (100.0, 50.0, 420.0, 250.0)
    assert f.at(a, full, "k", 0.0) == (100, 50, 420, 250)
    for k in range(1, 20):  # 1 px of projection noise: the crop stays put
        n = 1.0 if k % 2 else -1.0
        assert f.at(tuple(v + n for v in a), full, "k", k / 15) == (100, 50, 420, 250)
    b = (300.0, 50.0, 620.0, 250.0)  # a flick: moves from its first frame, there in ~3 tau
    t0 = 20 / 15
    first = f.at(b, full, "k", t0 + 1 / 15)
    assert (
        100 < first[0] < 300 and abs((first[3] - first[1]) / (first[2] - first[0]) - 0.625) < 0.01
    )
    xs = [f.at(b, full, "k", t0 + k / 15)[0] for k in range(2, 6)]
    assert all(x1 >= x0 for x0, x1 in zip([first[0], *xs], xs, strict=False)) and xs[-1] >= 295
    assert f.at(a, full, "other", 3.0) == (100, 50, 420, 250)  # a new frame size: a jump
    assert f.at(None, full, "other", 3.0 + 10.0) is None  # the whole frame: none
