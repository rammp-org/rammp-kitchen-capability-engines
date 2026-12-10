"""fridge_hook.handle_model.select: which of the learned detector's bar candidates is the handle, offline."""

import numpy as np

from fridge_hook import handle_model as hm


def _box(r0, r1, c0, c1):
    m = np.zeros((400, 640), bool)
    m[r0:r1, c0:c1] = True
    return m


DOOR = _box(0, 400, 100, 400)


def test_the_best_scoring_bar_on_the_door_is_the_handle():
    on_door = _box(100, 300, 300, 320)
    better_off_door = _box(100, 300, 500, 520)  # 100 px clear of the door: a cabinet edge, say
    score, bar, door = hm.select([(0.6, on_door), (0.9, better_off_door)], [], [(0.8, DOOR)])
    assert score == 0.6
    assert bar is on_door
    assert door.sum() == DOOR.sum()


def test_a_bar_seen_edge_on_counts_when_only_its_end_touches_the_door():
    """Side on, the bar stands off the door and only its end is near it: 4 % of its pixels is enough."""
    edge_on = _box(100, 300, 411, 431)  # its first column of 20 (5 %) within NEAR_PX of the door's last (399)
    score, bar, _ = hm.select([(0.5, edge_on)], [], [(0.8, DOOR)])
    assert bar is edge_on
    score, bar, _ = hm.select([(0.5, _box(100, 300, 412, 432))], [], [(0.8, DOOR)])  # a column further: off it
    assert bar is None


def test_the_plate_alone_places_the_bar():
    plate = _box(80, 320, 520, 540)
    bar = _box(100, 300, 545, 560)
    score, found, door = hm.select([(0.7, bar)], [(0.9, plate)], [])
    assert found is bar
    assert door.sum() == plate.sum()


def test_no_plate_or_door_is_no_handle():
    assert hm.select([(0.9, _box(100, 300, 300, 320))], [], []) == (None, None, None)


def test_no_bar_on_the_door_returns_the_door():
    score, bar, door = hm.select([], [], [(0.8, DOOR)])
    assert score is None and bar is None
    assert door.sum() == DOOR.sum()
