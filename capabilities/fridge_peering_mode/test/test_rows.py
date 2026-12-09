"""rows.py (grouping, ordering, the selection) and poses.py (where the camera goes)."""

import math

import numpy as np
import pytest
from fridge_peering_mode import poses
from fridge_peering_mode import rows as rw
from fridge_peering_mode.items import Item, from_front, to_front

N, A, UP = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
FRONT = dict(
    origin=np.array([0.8, 0.0, 0.3]),
    R=np.column_stack([-A, -UP, N]),
    normal=N,
    width=0.45,
    height=0.83,
    depth=0.37,
)


def item(iid, lateral, bottom, size=(0.06, 0.06, 0.1), depth=0.15):
    h = bottom + size[2] / 2
    c = from_front(FRONT, (depth + size[0] / 2, lateral, h))
    cls = iid.rsplit("_", 1)[0]
    return Item(iid, cls, 0.8, tuple(c), size, depth, lateral, h, bottom, (0, 0, 1, 1), 0)


# R3's scene: 2 food containers and a can on the top shelf, a cup on the bottom one
TOP = [item("food_1", 0.12, 0.10), item("can_1", 0.0, 0.11), item("food_2", -0.12, 0.09)]
BOTTOM = [item("cup_1", 0.05, -0.25)]


def test_rows_top_to_bottom_left_to_right():
    rows = rw.group_rows(BOTTOM + TOP[::-1], 0.08)
    assert [[i.item_id for i in r.items] for r in rows] == [
        ["food_1", "can_1", "food_2"],
        ["cup_1"],
    ]
    assert [r.row_id for r in rows] == [0, 1]


def test_rows_chain_within_the_gap():
    # 0.0, -0.07, -0.14: each within 0.08 of the last -> one row; then a 0.09 gap -> a new row
    its = [
        item("a_1", 0, 0.0),
        item("b_1", 0.1, -0.07),
        item("c_1", 0.2, -0.14),
        item("d_1", 0, -0.23),
    ]
    rows = rw.group_rows(its, 0.08)
    assert [len(r.items) for r in rows] == [3, 1]


def test_no_items_no_rows():
    assert rw.group_rows([], 0.08) == []


def test_closest_row_to_the_arm():
    rows = rw.group_rows(TOP + BOTTOM, 0.08)
    # the arm's base at S's origin, 0.3 m below the front's centre: the bottom row is closer
    assert rw.closest_row(rows, (0.0, 0.0, 0.0)) == 1
    assert rw.closest_row(rows, (0.0, 0.0, 0.8)) == 0


def test_row_names():
    assert [rw.row_name(i, 2) for i in range(2)] == ["top", "bottom"]
    assert [rw.row_name(i, 3) for i in range(3)] == ["top", "middle", "bottom"]
    assert rw.row_name(0, 1) == "row 1" and rw.row_name(2, 4) == "row 3"


def shelf(row=0, col=None):
    return rw.Shelf(rw.group_rows(TOP + BOTTOM, 0.08), row, col)


def test_selection_starts_in_the_middle():
    assert shelf().selected.item_id == "can_1"
    assert shelf(1).selected.item_id == "cup_1"


def test_left_right_moves_only_the_highlight():
    s = shelf()
    assert s.step(rw.LEFT) is False and s.selected.item_id == "food_1"
    assert not s.can_step(rw.LEFT) and s.step(rw.LEFT) is False
    assert s.selected.item_id == "food_1"
    s.step(rw.RIGHT)
    s.step(rw.RIGHT)
    assert s.selected.item_id == "food_2" and not s.can_step(rw.RIGHT)


def test_up_down_change_rows_to_the_nearest_item_across():
    s = shelf(0, 0)  # food_1 at +0.12
    assert not s.can_step(rw.UP)
    assert s.step(rw.DOWN) is True and s.selected.item_id == "cup_1"
    assert not s.can_step(rw.DOWN)
    assert s.step(rw.UP) is True and s.selected.item_id == "can_1"  # cup at 0.05: can at 0.0


def test_remove_an_unselected_item_keeps_the_selection():
    s = shelf(0, 2)
    assert s.remove({"food_1"}) is False
    assert s.selected.item_id == "food_2" and s.col == 1


def test_remove_the_selection_selects_its_right_neighbour_else_left():
    s = shelf(0, 1)
    assert s.remove({"can_1"}) is False and s.selected.item_id == "food_2"
    assert s.remove({"food_2"}) is False and s.selected.item_id == "food_1"


def test_an_emptied_row_disappears():
    s = shelf(1)
    assert s.remove({"cup_1"}) is True
    assert len(s.rows) == 1 and s.selected.item_id == "can_1"
    s2 = shelf(0, 0)
    assert s2.remove({"food_1", "can_1", "food_2"}) is True
    assert s2.selected.item_id == "cup_1" and s2.current.row_id == 1


def test_removing_everything():
    s = shelf()
    assert s.remove({"food_1", "can_1", "food_2", "cup_1"}) is True and s.empty


def test_a_row_elsewhere_emptying_keeps_the_view():
    s = shelf(0, 1)
    assert s.remove({"cup_1"}) is False and s.selected.item_id == "can_1"
    assert not s.can_step(rw.DOWN)


# ------------------------------------------------------------------ poses


def test_level_camera_is_upright_looking_in():
    R = poses.level_camera(FRONT)
    assert np.allclose(R[:, 2], N) and np.allclose(R[:, 1], -UP) and np.allclose(R[:, 0], -A)
    assert np.allclose(R.T @ R, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)


def test_fov():
    K = [[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]]
    h, v = poses.fov(K, 640, 480)
    assert h == pytest.approx(2 * math.atan(320 / 400)) and v == pytest.approx(2 * math.atan(0.6))


def test_scan_candidates():
    c = poses.scan_candidates(FRONT, 0.25, 0.5, [0.1, 0.2], [0.0, 0.1])
    assert c[0] == pytest.approx((-0.1, 0.0, 0.83 / 4))
    assert c[1] == pytest.approx((-0.2, 0.0, 0.83 / 4))
    assert c[2] == pytest.approx((-0.1, 0.0, 0.83 / 4 + 0.1))
    assert len(c) == 4
    lat, _ = poses.face_point(FRONT, 0.75, 0.5)
    assert lat == pytest.approx(-0.1125)  # 3/4 across from the left: right of centre


def test_row_view_fits_the_row():
    hfov, vfov = math.radians(87), math.radians(58)
    q, fits = poses.row_view(TOP, hfov, vfov, 0.03, (0.15, 0.45))
    assert fits
    # centred across the items (-0.15 .. +0.15) and on their height span (0.09 .. 0.21)
    assert q[1] == pytest.approx(0.0) and q[2] == pytest.approx(0.15)
    need = (0.15 + 0.03) / math.tan(hfov / 2)
    assert q[0] == pytest.approx(0.15 - need)
    # every item's box inside the image from there
    p, R = poses.camera_pose(FRONT, q)
    for it in TOP:
        c = R.T @ (np.asarray(it.center) - p)
        assert abs(math.atan2(c[0], c[2])) < hfov / 2


def test_row_view_clamps_to_its_standoffs():
    q, fits = poses.row_view(BOTTOM, 1.5, 1.0, 0.03, (0.25, 0.45))
    assert fits and q[0] == pytest.approx(0.15 - 0.25)
    q, fits = poses.row_view(TOP, 0.3, 0.3, 0.03, (0.15, 0.30))
    assert not fits and q[0] == pytest.approx(0.15 - 0.30)


def test_grab_view_centres_on_the_item():
    q = poses.grab_view(BOTTOM[0], 0.30)
    p, R = poses.camera_pose(FRONT, q)
    c = R.T @ (np.asarray(BOTTOM[0].center) - p)
    assert c[0] == pytest.approx(0.0, abs=1e-9) and c[1] == pytest.approx(0.0, abs=1e-9)
    assert to_front(FRONT, p)[0] == pytest.approx(0.15 - 0.30)


def test_select_by_id_moves_the_selection_and_says_whether_the_row_changed():
    sh = rw.Shelf(rw.group_rows(TOP + BOTTOM, 0.08))
    first = sh.current.row_id
    other = next(i for r in sh.rows if r.row_id != first for i in r.items)
    same = sh.current.items[-1]
    assert sh.select(same.item_id) is False and sh.selected is same
    assert sh.select(other.item_id) is True and sh.selected is other
    assert sh.select("nothing_1") is None and sh.selected is other
