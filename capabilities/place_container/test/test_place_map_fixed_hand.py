"""place_map's fixed hand (the node's place_fixed_hand): which spots keep their stored hand, and the side check's
footprint and corridor on the look's top-view grid of what stands on the table."""

import math

import numpy as np
import pytest

from place_container import place_map as PM

CELL = 0.01
LO = np.array([0.4, -0.8])
R = 0.07  # the container's footprint radius


def grid():
    return np.zeros((int(1.0 / CELL), int(1.6 / CELL)), bool)


def stand(g, x, y, half=0.02):
    """Something standing at (x, y), half m each way."""
    i0, j0 = np.floor((np.array([x - half, y - half]) - LO) / CELL).astype(int)
    i1, j1 = np.floor((np.array([x + half, y + half]) - LO) / CELL).astype(int)
    g[i0 : i1 + 1, j0 : j1 + 1] = True
    return g


def test_hand_labels_parse_and_match_within_the_tolerance():
    labels = ["-30 deg", "-39 deg (straight out from the base)", "-60 deg", "+0 deg", "nonsense"]
    assert PM.hand_of(labels[1]) == -39.0 and math.isnan(PM.hand_of(labels[4]))
    assert PM.hand_matches(labels, -30.0, 8.0).tolist() == [True, False, False, False, False]
    assert PM.hand_matches(labels, -30.0, 10.0).tolist() == [True, True, False, False, False]


def test_nothing_standing_blocks_nothing():
    assert not PM.blocked([0.75], [-0.13], -30.0, R, grid(), LO, CELL).any()


def test_something_in_the_footprint_blocks():
    assert PM.blocked([0.75], [-0.13], -30.0, R, stand(grid(), 0.75, -0.13), LO, CELL)[0]


def test_something_behind_the_spot_along_the_hand_blocks_but_not_ahead_or_to_the_side():
    a = math.radians(-30.0)
    ahead = np.array([math.cos(a), math.sin(a)])
    spot = np.array([0.75, -0.13])
    behind = spot - ahead * (R + 0.15)  # in the corridor, where the hand and wrist come from
    front = spot + ahead * (R + 0.15)  # past the spot: the hand never goes there
    side = spot + np.array([-ahead[1], ahead[0]]) * (R + 0.15)  # beside, outside the 12 cm strip
    assert PM.blocked([spot[0]], [spot[1]], -30.0, R, stand(grid(), *behind), LO, CELL)[0]
    assert not PM.blocked([spot[0]], [spot[1]], -30.0, R, stand(grid(), *front), LO, CELL)[0]
    assert not PM.blocked([spot[0]], [spot[1]], -30.0, R, stand(grid(), *side), LO, CELL)[0]


def test_past_the_corridors_end_does_not_block():
    a = math.radians(-30.0)
    ahead = np.array([math.cos(a), math.sin(a)])
    far = np.array([0.75, -0.13]) - ahead * (R + PM.CORRIDOR_LENGTH_M + 0.06)
    assert not PM.blocked([0.75], [-0.13], -30.0, R, stand(grid(), *far), LO, CELL)[0]


def test_many_spots_at_once():
    g = stand(grid(), 0.75, -0.13)
    out = PM.blocked([0.75, 1.0, 0.6], [-0.13, 0.4, 0.5], -30.0, R, g, LO, CELL)
    assert out.tolist() == [True, False, False]


@pytest.mark.parametrize("hand", [-30.0, 0.0, -75.0])
def test_off_the_grid_counts_as_unseen_not_blocked(hand):
    assert not PM.blocked([0.41], [-0.79], hand, R, stand(grid(), 1.3, 0.7), LO, CELL)[0]
