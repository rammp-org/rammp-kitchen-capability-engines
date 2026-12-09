"""handle_label.py: only the drinking cup (a blue handle beside it in the scan image) is labelled
"cup: blue handle"; every other cup reads "cup". On a real scan (snorlax 12-09, test/data) and on
that scan with blue painted in. No ROS."""

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from fridge_peering_mode import handle_label as hl
from fridge_peering_mode import pan
from fridge_peering_mode.items import Item, project_box
from fridge_peering_mode.shelf_grab import shown_name

# a recorded scan, kept out of git (.gitignore's data/, as box_opening's fixtures): a test that
# reads it skips when it is not there
DATA = Path(__file__).resolve().parent / "data" / "scan_20261209-153054"


def scan():
    if not DATA.with_suffix(".json").exists():
        pytest.skip(f"the recorded scan {DATA.name} is not in test/data (git ignores it)")
    d = json.loads(DATA.with_suffix(".json").read_text())
    front = {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in d["front"].items()}
    items = [
        Item(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in i.items()})
        for i in d["items"]
    ]
    rgb = cv2.cvtColor(cv2.imread(str(DATA.with_suffix(".png"))), cv2.COLOR_BGR2RGB)
    s = d["still"]
    still = pan.Still(rgb, np.asarray(s["T_cam_S"]), np.asarray(s["K"]), s["width"], s["height"])
    return front, items, still


def as_array(image):
    return image, False


def marked(front, items, still):
    return {i.item_id: i.handle for i in hl.mark(items, [still], front, as_array)}


def test_on_the_real_scan_only_the_drinking_cup_has_a_blue_handle():
    front, items, still = scan()
    # cup_3 and cup_4 are the drinking cup (found twice), its blue handle on its left; cup_1 a
    # white mug under the blue bowl's shelf, cup_2 a red-and-white cup
    assert marked(front, items, still) == {
        "can_1": False,
        "cup_1": False,
        "cup_2": False,
        "cup_3": True,
        "cup_4": True,
        "food_container_1": False,
    }


def test_labels_say_the_grab():
    front, items, still = scan()
    names = {i.item_id: shown_name(i) for i in hl.mark(items, [still], front, as_array)}
    assert names["cup_3"] == "cup: blue handle" and names["cup_1"] == "cup"
    assert names["can_1"] == "can" and names["food_container_1"] == "food container"


def test_the_handle_side_and_its_share_of_the_band():
    front, items, still = scan()
    cup = next(i for i in items if i.item_id == "cup_3")
    side, frac = hl.blue_beside(cup, items, front, hl.blue_mask(still.image, False),
                                still.T_cam_S, still.K)  # fmt: skip
    assert side == 1 and 0.1 < frac < 0.3  # left as the user sees it


def _paint_beside(still, front, cup, side, rgb=(0, 25, 45)):
    """A dark blue handle-sized patch painted on `side` of `cup` in the scan image."""
    img = still.image.copy()
    uv = hl.bands(cup, front, still.T_cam_S, still.K)[side]
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 1)
    ys, xs = np.nonzero(m)
    x0, x1 = np.percentile(xs, [30, 70]).astype(int)
    img[ys.min() : ys.max(), x0:x1] = rgb
    return replace(still, image=img)


def test_a_blue_handle_painted_beside_a_white_mug_makes_it_the_drinking_cup():
    front, items, still = scan()
    mug = next(i for i in items if i.item_id == "cup_1")
    painted = _paint_beside(still, front, mug, -1)
    assert marked(front, items, painted)["cup_1"] is True


def test_blue_inside_another_items_box_is_not_a_handle(monkeypatch):
    # the same patch, but the blue is a food container's (a bowl, a can's label) next to the mug
    front, items, still = scan()
    mug = next(i for i in items if i.item_id == "cup_1")
    painted = _paint_beside(still, front, mug, -1)
    uv = hl.bands(mug, front, still.T_cam_S, still.K)[-1]
    x0, y0 = uv.min(axis=0) - 3
    x1, y1 = uv.max(axis=0) + 3
    box = Item("food_container_9", "food container", 0.9, mug.center, mug.size, mug.depth,
               mug.lateral, mug.height, mug.bottom, (0, 0, 1, 1), 0)  # fmt: skip
    monkeypatch.setattr(
        hl, "project_box", lambda o, *a: (x0, y0, x1, y1) if o is box else project_box(o, *a)
    )
    assert marked(front, items + [box], painted)["cup_1"] is False


def test_grey_white_or_red_beside_a_cup_is_not_blue():
    front, items, still = scan()
    mug = next(i for i in items if i.item_id == "cup_1")
    for rgb in ((60, 75, 80), (240, 240, 240), (200, 30, 40), (20, 20, 20)):
        assert marked(front, items, _paint_beside(still, front, mug, -1, rgb))["cup_1"] is False


def test_no_still_or_no_cup_changes_nothing():
    front, items, still = scan()
    assert hl.mark(items, [], front, as_array) == items
    cans = [i for i in items if i.cls != "cup"]
    assert hl.mark(cans, [still], front, as_array) == cans


def test_a_cup_without_the_flag_reads_cup():
    _, items, _ = scan()
    cup = next(i for i in items if i.cls == "cup")
    assert shown_name(cup) == "cup" and shown_name(replace(cup, handle=True)) == "cup: blue handle"


def test_the_check_is_cheap():
    import time

    front, items, still = scan()
    t0 = time.perf_counter()
    for _ in range(10):
        hl.mark(items, [still], front, as_array)
    assert (time.perf_counter() - t0) / 10 < 0.05


def test_the_drinking_cup_found_twice_is_one_item():
    # snorlax 12-09: SAM 3 found the drinking cup as cup_3 (the cup, 0.71) and cup_4 (cup and
    # handle, 0.58): centres 6.8 cm apart, past item_merge_m; one item now, cup_3's, its image
    # box the union of both
    from fridge_peering_mode.items import merge

    front, items, still = scan()
    merged = merge(items, 0.05)
    ids = {i.item_id for i in merged}
    assert ids == {"can_1", "cup_1", "cup_2", "cup_3", "food_container_1"}
    cup = next(i for i in merged if i.item_id == "cup_3")
    assert cup.box == (338.0, 63.75, 408.0, 134.0) and cup.score > 0.7
    assert cup.center == next(i for i in items if i.item_id == "cup_3").center
    assert marked(front, merged, still)["cup_3"] is True
