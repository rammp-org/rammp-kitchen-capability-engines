"""Where on the table there is room for the lid: what the scene camera (and
the wrist, at staging) see standing around the box, and the spots the lid
and the hand that carries it fit."""

import dataclasses
import math

import numpy as np
import pytest
from conftest import fixture_path

from box_opening.geometry import ang_diff, yaw_about_world_z
from box_opening.models.container import ContainerModel
from box_opening.perception import clear_table as ct

PINK = "capabilities/box_opening/config/containers/ankou_pink.yaml"
TABLE_Z = 0.187


@pytest.fixture(scope="module")
def pink():
    return ContainerModel.load(PINK)


def _flat(x0, x1, y0, y1, z, step=0.006):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step), indexing="ij")
    return np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, float(z))]


def _block(x0, x1, y0, y1, top, step=0.006):
    """A thing standing on the table: its top, and its four sides."""
    pts = [_flat(x0, x1, y0, y1, top, step)]
    for z in np.arange(TABLE_Z + 0.02, top, step):
        pts += [
            _flat(x0, x1, y0, y0 + step, z, step),
            _flat(x0, x1, y1 - step, y1, z, step),
            _flat(x0, x0 + step, y0, y1, z, step),
            _flat(x1 - step, x1, y0, y1, z, step),
        ]
    return np.concatenate(pts)


def _table(x0=0.25, x1=0.75, y0=-0.70, y1=0.20, holes=(), step=0.006):
    """The table's points, minus where things stand on it."""
    t = _flat(x0, x1, y0, y1, TABLE_Z, step)
    for hx0, hx1, hy0, hy1 in holes:
        t = t[~((t[:, 0] > hx0) & (t[:, 0] < hx1) & (t[:, 1] > hy0) & (t[:, 1] < hy1))]
    return t


def _spots(pink, tmap, box_xy, **kw):
    lid_h = pink.lid_dims[2]
    zone = kw.pop("zone", (0.28, 0.65, box_xy[1] - 0.45, box_xy[1] + 0.45))
    return ct.clear_spots(
        tmap,
        box_xy,
        zone,
        kw.pop("min_from_box", 0.198),
        lambda xy: pink.press_quat((xy[0], xy[1], TABLE_Z)),
        0.5 * pink.lid_dims[0],
        lid_h,
        pink.dims[2] + lid_h + 0.04,
        lid_h,
        **kw,
    )


BOX = (0.39, -0.20)
BOX_AT = (BOX[0] - 0.06, BOX[0] + 0.06, BOX[1] - 0.06, BOX[1] + 0.06)


def test_what_stands_is_measured_from_the_table_the_points_show_not_the_base_frames_z():
    """Through TF's mount the flatbot scene camera's table leans 6 deg: its
    far side read 3-4 cm "below" the table, and a plain z band called the
    whole far half off its edge. Heights are measured from the plane the
    same points show, so a leaning table is all table and what stands on it
    still stands."""
    lean = math.radians(6.0)
    t = _table(holes=[BOX_AT])
    pts = np.concatenate([t, _block(*BOX_AT, TABLE_Z + 0.121)])
    pts[:, 2] += (pts[:, 0] - BOX[0]) * math.tan(lean)  # the far side lower, as through a tilted mount
    pts[:, 2] -= 2 * (pts[:, 0] - BOX[0]) * math.tan(lean)
    tmap = ct.table_map([(pts, TABLE_Z)], BOX)
    X, Y = tmap.centres()
    on_table = (X > 0.55) & (X < 0.70) & (Y > -0.6) & (Y < 0.1)
    assert not np.isfinite(tmap.tall[on_table]).any() and not tmap.off[on_table].any()
    at_box = (np.abs(X - BOX[0]) < 0.04) & (np.abs(Y - BOX[1]) < 0.04)
    assert np.nanmin(tmap.tall[at_box]) == pytest.approx(0.121, abs=0.02)


def test_speckle_is_not_a_thing_and_a_thing_is():
    """A few flying pixels in a cell of table are not something standing
    there (17:57: two "13 cm" cells off the microwave's dark door); a thing
    a few cells across is."""
    rng = np.random.default_rng(3)
    t = _table()
    speck = np.c_[rng.uniform(0.45, 0.47, 6), rng.uniform(-0.50, -0.48, 6), np.full(6, TABLE_Z + 0.13)]
    can = _block(0.55, 0.61, 0.0, 0.06, TABLE_Z + 0.10)
    tmap = ct.table_map([(np.concatenate([t, speck, can]), TABLE_Z)], BOX)
    st = tmap.standing()
    assert not ((np.abs(st[:, 0] - 0.46) < 0.03) & (np.abs(st[:, 1] + 0.49) < 0.03)).any()
    assert ((st[:, 0] > 0.54) & (st[:, 0] < 0.62) & (st[:, 1] > -0.01) & (st[:, 1] < 0.07)).sum() >= 4


def _near_segment(xy, a, b):
    """How far each of the points `xy` lies from the segment a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.clip(((xy - a) @ (b - a)) / ((b - a) @ (b - a)), 0.0, 1.0)
    return np.hypot(*(xy - (a + t[:, None] * (b - a))).T)


def test_a_cameras_shadow_beside_the_box_is_not_the_tables_edge():
    """2026-12-03, run 20261203-204746: the scene camera's depth shadow of the open box read "below the table"
    in a streak beside it, where the held lid hid the table from the wrist's look, and every spot on that side
    was refused as past the table's edge. A patch the measured table encloses, narrower than a lid, is a
    shadow (SHADOW_EROSIONS): the map has no edge there."""
    a, b = (BOX[0] + 0.02, BOX[1] - 0.08), (BOX[0] + 0.12, BOX[1] - 0.26)
    t = _table(holes=[BOX_AT])
    near = _near_segment(t[:, :2], a, b) < 0.025
    shadow = t[near].copy()
    shadow[:, 2] = TABLE_Z - 0.06
    tmap = ct.table_map([(np.concatenate([t[~near], shadow, _block(*BOX_AT, TABLE_Z + 0.121)]), TABLE_Z)], BOX)
    assert near.sum() > 100 and not tmap.off.any()


def test_the_tables_edge_and_a_sink_stay_below_the_table():
    """What the shadow rule must not take: the table's edge (the floor past it runs out to what was not seen)
    and a sink inside the table (16 cm across: far wider than a lid's slot)."""
    sink_at = (0.55, 0.71, -0.05, 0.11)
    t = _table(y0=-0.45, holes=[sink_at])
    floor = _flat(0.25, 0.75, -0.70, -0.47, TABLE_Z - 0.70)
    sink = _flat(*sink_at, TABLE_Z - 0.20)
    tmap = ct.table_map([(np.concatenate([t, floor, sink]), TABLE_Z)], BOX)
    X, Y = tmap.centres()
    assert tmap.off[(Y < -0.49) & (Y > -0.68) & (X > 0.3) & (X < 0.7)].mean() > 0.9
    assert tmap.off[(X > 0.58) & (X < 0.68) & (Y > -0.02) & (Y < 0.08)].all()


def test_the_1757_spot_had_no_room_and_the_spot_it_finds_does(pink, monkeypatch):
    """Flatbot 2026-10-23 17:57, the scene camera's and the wrist's points
    (test/data/table_room_flatbot_20261023_1757.npz): the box at [0.394,
    -0.206] with a microwave standing 14 cm in front of it and a bin beside
    it. The lid went to [0.56, -0.37], on the microwave's front edge, and
    the wrist camera came down on the microwave. The map says that spot has
    no room, and finds one on the open table beyond the box, the hand turned
    so the wrist camera faces the open table. (2026-12-07: the scene camera alone is judged under the strict
    rule it was written for, unseen cells refusing a spot: since the owner's liberal spots of 2026-12-04
    (UNSEEN_REFUSES off, 5200dcd) the edge-on band it cannot vouch for is no longer a refusal, and every spot
    the room search finds is still asked off_table, by the map's own bounds.)"""
    f = np.load(fixture_path("table_room_flatbot_20261023_1757.npz"))
    shift = np.r_[f["wrist_box"] - f["scene_box"], 0.0]
    scene = f["scene_mm"] / 1000.0 + shift
    wrist = f["wrist_mm"] / 1000.0
    box = tuple(f["wrist_box"])
    tmap = ct.table_map([(scene, float(f["table_z"])), (wrist, float(f["table_z"]))], box)
    q = pink.press_quat((0.56, -0.37, TABLE_Z))
    room, _what = ct.clearance(tmap, (0.56, -0.37), q, 0.5 * pink.lid_dims[0], pink.lid_dims[2])
    assert room < -0.03
    spots, why = _spots(pink, tmap, box)
    assert spots and why is None, why
    best = spots[0]
    assert best.room_m >= 0.0
    assert math.hypot(best.xy[0] - 0.56, best.xy[1] + 0.37) > 0.25  # nowhere near the microwave
    assert best.xy[1] > box[1]  # the open side of the box
    # the scene camera alone cannot see that side (the box is at its frame's
    # edge), and edge-on it cannot vouch for the narrow band before the
    # microwave: no spot, and it says why
    monkeypatch.setattr(ct, "UNSEEN_REFUSES", True)
    alone = ct.table_map([(scene, float(f["table_z"]))], box)
    spots, why = _spots(pink, alone, box)
    assert not spots and "short of the room it needs" in why


def test_the_hand_turns_so_the_wrist_camera_faces_the_room(pink, monkeypatch):
    """A band of table between the near edge of what the camera saw and a
    20 cm wall standing across it: at the press attitude the wrist camera
    (65 mm out along the hand's y, world +x there) reaches over toward the
    wall, and turned half round it reaches past the near edge; turned a
    quarter it lies along the band, and the lid fits. (2026-12-07: the room
    under the strict rule it was written for, unseen cells refusing: since the
    owner's liberal spots of 2026-12-04 (UNSEEN_REFUSES off, 5200dcd) the room
    does not count the unseen cells past the near edge here; a floor the cameras
    saw there is `off` and still refuses.)"""
    with monkeypatch.context() as strict:
        strict.setattr(ct, "UNSEEN_REFUSES", True)
        _the_hand_turns_so_the_wrist_camera_faces_the_room(pink)


def _the_hand_turns_so_the_wrist_camera_faces_the_room(pink):
    wall = (0.53, 0.60, -0.70, 0.20)
    t = _table(x0=0.30, holes=[BOX_AT, wall])
    pts = np.concatenate([t, _block(*BOX_AT, TABLE_Z + 0.121), _block(*wall, TABLE_Z + 0.20)])
    tmap = ct.table_map([(pts, TABLE_Z)], BOX)
    xy = (0.42, -0.45)

    def room(turn):
        q = yaw_about_world_z(pink.press_quat((xy[0], xy[1], TABLE_Z)), turn)
        return ct.clearance(tmap, xy, q, 0.5 * pink.lid_dims[0], pink.lid_dims[2])

    assert room(0.0)[0] < 0 and room(0.0)[1] == "the wrist camera"
    assert room(math.pi)[0] < 0
    assert room(math.pi / 2)[0] >= 0 and room(-math.pi / 2)[0] >= 0
    spots, why = _spots(pink, tmap, BOX)
    assert any(abs(s.turn) == pytest.approx(math.pi / 2) and s.xy[0] >= 0.41 for s in spots), (spots, why)


def test_with_room_either_way_the_spot_the_hand_turns_less_to_goes_first(pink):
    """A band of table across the box, between a low block (5 cm: the
    fingers and the lid must miss it, the wrist camera rides over it) and
    a 13 cm wall (the wrist camera must miss it; the lid rides over it on
    the carry). The roomiest spot has the hand turned half round, the wrist
    camera facing away from the wall, with 45 mm or more to spare; the best
    with the hand unturned has less, but ENOUGH_M. That is room enough: the
    unturned spot goes first. 2026-10-29 12:02 took a spot with 46 mm to
    spare that the hand turned 91 deg to; joint_7 turned 151 deg, 6.0 s of
    the 7.8 s carry. Where only the turned spot has room, it is still the
    one."""
    low, wall = (0.20, 0.30, -0.70, 0.20), (0.575, 0.645, -0.70, 0.20)
    pts = np.concatenate(
        [
            _table(x0=0.20, holes=[BOX_AT, low, wall]),
            _block(*BOX_AT, TABLE_Z + 0.121),
            _block(*low, TABLE_Z + 0.05),
            _block(*wall, TABLE_Z + 0.13),
        ]
    )
    tmap = ct.table_map([(pts, TABLE_Z)], BOX)

    def room(xy, turn):
        q = yaw_about_world_z(pink.press_quat((xy[0], xy[1], TABLE_Z)), turn)
        return ct.clearance(tmap, xy, q, 0.5 * pink.lid_dims[0], pink.lid_dims[2])[0]

    roomiest = (0.44, -0.45)
    assert room(roomiest, math.pi) >= 0.045 and room(roomiest, 0.0) < 0
    spots, why = _spots(pink, tmap, BOX)
    assert spots and all(s.turn == 0.0 for s in spots), (spots, why)
    assert ct.ENOUGH_M <= spots[0].room_m < room(roomiest, math.pi) - 0.02
    # where only half round has room, the spot is still found, turned
    spots, why = _spots(pink, tmap, BOX, zone=(0.48, 0.48, -0.65, -0.45))
    assert spots and all(abs(s.turn) == pytest.approx(math.pi) for s in spots), why
    assert room(spots[0].xy, 0.0) < 0 and room(spots[0].xy, math.pi / 2) < 0 and room(spots[0].xy, -math.pi / 2) < 0


def test_the_hands_rotation_is_counted_from_where_it_holds_the_lid(pink):
    """Each spot's `rotation` is how far the hand turns about the vertical
    from where it holds the lid to where it comes down there, and it is
    what ranks the spots with room enough, not the turn from the press
    attitude alone. The press attitude is fixed in the world, so from the
    hand facing as at the box it is the turn; from a hand facing 115 deg
    the other way (the arm's FK says where), the spot it turns least to
    goes first: a quarter turn back. With the attitude steered to each
    spot's bearing, the spot's bearing round the box counts too."""
    tmap = ct.table_map([(np.concatenate([_table(holes=[BOX_AT]), _block(*BOX_AT, TABLE_Z + 0.121)]), TABLE_Z)], BOX)

    def same(a, b):
        return abs(ang_diff(a, b)) < 1e-9

    judged = []
    spots, _why = _spots(pink, tmap, BOX, judged_out=judged)
    assert spots[0].turn == 0.0 and all(same(s.rotation, s.turn) for s in judged)
    facing = ct.hand_yaw(pink.press_quat((BOX[0], BOX[1], TABLE_Z))) - 2.0
    judged = []
    spots, _why = _spots(pink, tmap, BOX, judged_out=judged, hand_at=facing)
    for s in judged:
        down = ct.hand_yaw(yaw_about_world_z(pink.press_quat((s.xy[0], s.xy[1], TABLE_Z)), s.turn))
        assert same(s.rotation, down - facing)
    assert spots and all(s.turn == pytest.approx(-math.pi / 2) for s in spots)
    assert spots[0].rotation == pytest.approx(2.0 - math.pi / 2)
    # steered: the hand faces each spot's bearing from the arm, turned
    steered = dataclasses.replace(pink, press_yaw_steer=True)
    judged = []
    spots, _why = _spots(steered, tmap, BOX, judged_out=judged)
    for s in judged:
        assert same(s.rotation, math.atan2(s.xy[1], s.xy[0]) - math.atan2(BOX[1], BOX[0]) + s.turn)
    assert spots[0].turn == 0.0 and abs(spots[0].rotation) < ct.ROTATION_STEP_RAD / 2


def test_the_room_judged_once_is_ranked_again_for_another_hand_without_judging_it_again(pink, monkeypatch):
    """reach_lid_off.room_ahead judges the room while the press flies, the
    way the hand will face not known yet; the grip's lookahead ranks the
    spots from that cache for the hand as it faces: the spots judged
    afresh, and no spot's room judged twice."""
    tmap = ct.table_map([(np.concatenate([_table(holes=[BOX_AT]), _block(*BOX_AT, TABLE_Z + 0.121)]), TABLE_Z)], BOX)
    facing = ct.hand_yaw(pink.press_quat((BOX[0], BOX[1], TABLE_Z))) - 2.0
    fresh = _spots(pink, tmap, BOX, hand_at=facing)
    cache = {}
    _spots(pink, tmap, BOX, cache=cache)  # as the press flies: the hand as at the box
    calls = []
    real_c, real_cc = ct.clearance, ct.carry_clearance
    monkeypatch.setattr(ct, "clearance", lambda *a, **k: calls.append(1) or real_c(*a, **k))
    monkeypatch.setattr(ct, "carry_clearance", lambda *a, **k: calls.append(1) or real_cc(*a, **k))
    again = _spots(pink, tmap, BOX, hand_at=facing, cache=cache)
    assert again == fresh and fresh[0] and calls == []


def test_no_lid_goes_past_the_tables_edge_or_where_the_camera_could_not_see(pink):
    """Past the table's far edge the camera sees the floor: no lid goes
    down there, and none past where it saw the table end. Since the owner's
    2026-12-04 (UNSEEN_REFUSES off) a cell it did not see refuses nothing,
    but the table it saw still bounds the spots (off_table, table_bounds)."""
    t = _table(x1=0.50, holes=[BOX_AT])
    floor = _flat(0.50, 0.80, -0.70, 0.20, TABLE_Z - 0.70)
    pts = np.concatenate([t, floor, _block(*BOX_AT, TABLE_Z + 0.121)])
    tmap = ct.table_map([(pts, TABLE_Z)], BOX)
    spots, _why = _spots(pink, tmap, BOX)
    lid_r = 0.5 * pink.lid_dims[0]
    assert spots and all(s.xy[0] + lid_r <= 0.50 for s in spots)
    unseen = ct.table_map(
        [(np.concatenate([_table(y0=-0.70, y1=-0.10, holes=[BOX_AT]), _block(*BOX_AT, TABLE_Z + 0.121)]), TABLE_Z)], BOX
    )
    spots, _why = _spots(pink, unseen, BOX)
    quat = pink.press_quat((0.0, 0.0, TABLE_Z))
    assert spots and all(
        ct.off_table(unseen, s.xy, quat, lid_r, pink.lid_dims[2]) is not None or s.xy[1] + lid_r <= -0.10 for s in spots
    )
    assert "past where it may on the table" in ct.off_table(unseen, (BOX[0], 0.0), quat, lid_r, pink.lid_dims[2])


def test_the_carry_clears_what_stands_between_the_box_and_the_spot(pink):
    """The hand flies the lid over at the carry's height, the wrist camera
    ~29 cm up: a tall thing between the box and a spot that is clear itself
    rules that spot out; a short one does not."""
    lid_h = pink.lid_dims[2]
    carry_tips = pink.dims[2] + lid_h + 0.04
    post = (0.37, 0.41, -0.06, -0.02)
    t = _table(holes=[BOX_AT, post])
    for top, blocked in ((TABLE_Z + 0.40, True), (TABLE_Z + 0.08, False)):
        pts = np.concatenate([t, _block(*BOX_AT, TABLE_Z + 0.121), _block(*post, top)])
        tmap = ct.table_map([(pts, TABLE_Z)], BOX)
        room, what, _at = ct.carry_clearance(tmap, BOX, (0.39, 0.10), 0.5 * pink.lid_dims[0], carry_tips, lid_h)
        assert (room < 0) == blocked, (room, what)


def test_the_wrist_seeing_a_cell_bare_outvotes_the_scene_cameras_speckle_there():
    """Edge-on, the scene camera speckles a patch of table with points
    standing a few cm up; the wrist, looking straight down, saw it bare.
    Their points pool, and the bare table wins."""
    rng = np.random.default_rng(5)
    patch = np.c_[rng.uniform(0.44, 0.50, 60), rng.uniform(-0.46, -0.40, 60), TABLE_Z + rng.uniform(0.03, 0.08, 60)]
    scene = np.concatenate([_table(step=0.012), patch])
    wrist = _flat(0.30, 0.60, -0.55, -0.30, TABLE_Z, step=0.004)
    for clouds, stands in (([(scene, TABLE_Z)], True), ([(scene, TABLE_Z), (wrist, TABLE_Z)], False)):
        tmap = ct.table_map(clouds, BOX)
        X, Y = tmap.centres()
        at = (np.abs(X - 0.47) < 0.03) & (np.abs(Y + 0.43) < 0.03)
        assert np.isfinite(tmap.tall[at]).any() == stands


def test_the_wrist_frame_is_points_in_the_base_frame():
    """A frame straight down from 0.35 m over a table: every point lands on it."""
    k = np.array([[400.0, 0, 320], [0, 400.0, 200], [0, 0, 1]])
    depth = np.full((400, 640), 0.35, np.float32)
    rot = np.diag([1.0, -1.0, -1.0])  # looking down
    pts = ct.depth_points(depth, k, rot, [0.45, -0.2, TABLE_Z + 0.35])
    assert np.allclose(pts[:, 2], TABLE_Z, atol=1e-6)
    assert pts[:, 0].min() == pytest.approx(0.45 - 320 / 400 * 0.35, abs=0.01)


def _covered(boxes, x, y, z=None):
    """Is (x, y) — up to height z, when given — inside one of the cuboids?"""
    for b in boxes:
        (bx, by, bz), (dx, dy, dz) = b["position"], b["dims"]
        if abs(x - bx) <= dx / 2 + 1e-9 and abs(y - by) <= dy / 2 + 1e-9 and (z is None or z <= bz + dz / 2 + 1e-9):
            return True
    return False


def _1757_map():
    f = np.load(fixture_path("table_room_flatbot_20261023_1757.npz"))
    scene = f["scene_mm"] / 1000.0 + np.r_[f["wrist_box"] - f["scene_box"], 0.0]
    box, tz = tuple(f["wrist_box"]), float(f["table_z"])
    return ct.table_map([(scene, tz), (f["wrist_mm"] / 1000.0, tz)], box), box, tz


def test_what_stands_becomes_the_planners_cuboids_never_over_the_box_or_the_lid_spot(pink):
    """17:57's map as the planner's world (press_demo.adopt_seen): what
    stands is inside cuboids at least as tall — the microwave the wrist
    camera came down on among them — none covers the box (its own cuboid
    does) or free table where the hand comes down at the lid's spot, and
    they fit in the planner's cache."""
    tm, box, tz = _1757_map()
    spots, _why = _spots(pink, tm, box)
    boxes, note = ct.obstacle_boxes(tm, tz, box, 0.0525, keep_clear=[s.xy for s in spots])
    assert 0 < len(boxes) <= ct.PLANNER_BOXES and note["left_out"] == 0
    assert all(b["name"].startswith("seen_") for b in boxes)
    assert all(b["position"][2] - b["dims"][2] / 2 == pytest.approx(tz) for b in boxes)  # standing on the table
    X, Y = tm.centres()
    stands = np.isfinite(tm.tall)
    reach = 0.0525 + ct.BOX_CLEAR_M
    by_box = (np.abs(X - box[0]) - 0.01 < reach) & (np.abs(Y - box[1]) - 0.01 < reach)
    kept = [
        _covered(boxes, X[i, j], Y[i, j], tz + tm.tall[i, j])
        for i, j in zip(*np.nonzero(stands & ~by_box), strict=False)
    ]
    assert np.mean(kept) > 0.97  # all but the box's remnants
    assert not any(_covered(boxes, X[i, j], Y[i, j]) for i, j in zip(*np.nonzero(by_box), strict=False))
    for s in spots:
        gap = np.hypot(ct._to_square(X - s.xy[0], 0.01), ct._to_square(Y - s.xy[1], 0.01))
        near = ~stands & (gap <= ct.KEEP_CLEAR_M)
        assert not any(_covered(boxes, X[i, j], Y[i, j]) for i, j in zip(*np.nonzero(near), strict=False))
    assert _covered(boxes, 0.56, -0.37, tz + 0.13)  # where the lid went at 17:57, as high as the camera hit


def test_what_stands_against_the_arm_is_the_arm(pink):
    """A frame with the arm in it: what reaches within ARM_CLEAR_M of the
    arm's centre line is left out — in the planner's world it would put
    every start in collision — and nothing merged covers the arm's place."""
    post = (0.53, 0.57, -0.02, 0.02)
    pts = np.concatenate(
        [_table(holes=[BOX_AT, post]), _block(*BOX_AT, TABLE_Z + 0.121), _block(*post, TABLE_Z + 0.30)]
    )
    tm = ct.table_map([(pts, TABLE_Z)], BOX)
    low_arm = [(0.40, 0.0, TABLE_Z + 0.35), (0.70, 0.0, TABLE_Z + 0.35)]  # 5 cm over the post
    boxes, note = ct.obstacle_boxes(tm, TABLE_Z, BOX, 0.0525, arm_points=low_arm)
    assert note["under_arm"] > 0 and not _covered(boxes, 0.55, 0.0)
    high_arm = [(0.40, 0.0, TABLE_Z + 0.60), (0.70, 0.0, TABLE_Z + 0.60)]
    boxes, note = ct.obstacle_boxes(tm, TABLE_Z, BOX, 0.0525, arm_points=high_arm)
    assert note["under_arm"] == 0 and _covered(boxes, 0.55, 0.0, TABLE_Z + 0.29)


def test_more_things_than_the_planner_holds_merge_into_fewer_cuboids_around_the_lid_spot():
    """55 posts are more cuboids than the planner's cache takes: they
    merge, each still inside a cuboid as tall, none over the box or the
    free table by the lid's spot."""
    box, spot = (0.48, -0.20), (0.48, 0.06)
    posts = [
        (x - 0.02, x + 0.02, y - 0.02, y + 0.02)
        for x in np.arange(0.24, 0.73, 0.08)
        for y in np.arange(-0.56, 0.17, 0.08)
        if math.hypot(x - box[0], y - box[1]) >= 0.14 and math.hypot(x - spot[0], y - spot[1]) >= 0.12
    ]
    pts = np.concatenate(
        [_table(x0=0.20, x1=0.80, y0=-0.62, y1=0.22, holes=posts)]
        + [_block(*p, TABLE_Z + 0.05 + 0.002 * k) for k, p in enumerate(posts)]
    )
    tm = ct.table_map([(pts, TABLE_Z)], box)
    assert len(posts) > ct.PLANNER_BOXES
    boxes, note = ct.obstacle_boxes(tm, TABLE_Z, box, 0.0525, keep_clear=[spot])
    assert len(boxes) == ct.PLANNER_BOXES and note["left_out"] == 0 and note["free_blocked"] > 0
    for k, (x0, x1, y0, y1) in enumerate(posts):
        assert _covered(boxes, 0.5 * (x0 + x1), 0.5 * (y0 + y1), TABLE_Z + 0.05 + 0.002 * k - 0.01)
    X, Y = tm.centres()
    near = ~np.isfinite(tm.tall) & (
        np.hypot(ct._to_square(X - spot[0], 0.01), ct._to_square(Y - spot[1], 0.01)) <= ct.KEEP_CLEAR_M
    )
    assert near.any() and not any(_covered(boxes, X[i, j], Y[i, j]) for i, j in zip(*np.nonzero(near), strict=False))
    assert not _covered(boxes, *box)


# --- the batched spot judging: the same answers as one spot at a time -------------


def _random_map(rng, box):
    """A table round `box` with things standing on it, holes the camera did
    not see into and a stretch past the table's edge, drawn by `rng`."""
    pts = [_table(holes=[BOX_AT]), _block(*BOX_AT, TABLE_Z + 0.121)]
    for _ in range(int(rng.integers(0, 5))):
        cx, cy = rng.uniform(0.28, 0.72), rng.uniform(-0.65, 0.15)
        w, d, h = rng.uniform(0.02, 0.12), rng.uniform(0.02, 0.12), rng.uniform(0.01, 0.3)
        pts.append(_block(cx - w, cx + w, cy - d, cy + d, TABLE_Z + h))
    t = np.concatenate(pts)
    for _ in range(int(rng.integers(0, 3))):  # what it did not see
        cx, cy, r = rng.uniform(0.3, 0.7), rng.uniform(-0.6, 0.1), rng.uniform(0.03, 0.1)
        t = t[np.hypot(t[:, 0] - cx, t[:, 1] - cy) > r]
    if rng.random() < 0.5:  # past the table's edge: the floor
        edge = rng.uniform(0.55, 0.7)
        t[t[:, 0] > edge, 2] = TABLE_Z - 0.4
    return ct.table_map([(t, TABLE_Z)], box)


def _both(pink, tmap, box, monkeypatch, **kw):
    """clear_spots batched and one spot at a time: (spots, why, judged, cache) each."""
    out = []
    for batched in (True, False):
        monkeypatch.setattr(ct, "BATCHED_SPOTS", batched)
        judged, cache = [], {}
        spots, why = _spots(pink, tmap, box, judged_out=judged, cache=cache, **kw)
        out.append((spots, why, judged, list(cache.items())))
    return out


@pytest.mark.parametrize("seed", range(12))
def test_the_batched_spot_judging_says_exactly_what_the_loop_says(pink, monkeypatch, seed):
    """Sweep lid_spot-fastspots, rebuilt: the same spots, rooms, turns,
    rotations, why, every judged spot in the same order and the same
    cache in the same order — equal, not near — and the cached re-rank for
    another hand as well."""
    rng = np.random.default_rng(seed)
    tmap = _random_map(rng, BOX)
    fast, loop = _both(pink, tmap, BOX, monkeypatch)
    assert fast == loop
    hand = float(rng.uniform(-math.pi, math.pi))
    for batched in (True, False):  # the re-rank from the cache: nothing judged again either way
        monkeypatch.setattr(ct, "BATCHED_SPOTS", batched)
        cache = dict(fast[3])
        monkeypatch.setattr(ct, "clearance", lambda *a, **k: pytest.fail("judged again"))
        again = _spots(pink, tmap, BOX, cache=cache, hand_at=hand)
        monkeypatch.undo()
        assert again == _spots(pink, tmap, BOX, cache=dict(loop[3]), hand_at=hand)


def test_the_batched_spot_judging_on_1757s_map_says_what_the_loop_says(pink, monkeypatch):
    tmap, box, _tz = _1757_map()
    fast, loop = _both(pink, tmap, box, monkeypatch)
    assert fast == loop and fast[0]  # a spot, and the same one


def test_the_batched_clearance_is_clearance_spot_by_spot(pink):
    """clearance_batch and carry_clearance_fast: the same floats as clearance
    and carry_clearance, at spots near the map's edge too, in batches
    smaller than the spots asked."""
    rng = np.random.default_rng(7)
    tmap = _random_map(rng, BOX)
    xys = [(float(rng.uniform(-0.5, 1.3)), float(rng.uniform(-1.1, 0.7))) for _ in range(300)]
    quats = [yaw_about_world_z(pink.press_quat((x, y, TABLE_Z)), float(rng.uniform(-3, 3))) for x, y in xys]
    lid_r, lid_h = 0.5 * pink.lid_dims[0], pink.lid_dims[2]
    want = [ct.clearance(tmap, xy, q, lid_r, lid_h) for xy, q in zip(xys, quats, strict=True)]
    assert ct.clearance_batch(tmap, xys, quats, lid_r, lid_h, batch=37) == want
    for xy in xys[:40]:
        args = (tmap, BOX, xy, lid_r, pink.dims[2] + lid_h + 0.04, lid_h)
        assert ct.carry_clearance_fast(*args) == ct.carry_clearance(*args)


def test_a_batch_that_fails_is_judged_spot_by_spot(pink, monkeypatch, capsys):
    tmap = _random_map(np.random.default_rng(3), BOX)
    want = _spots(pink, tmap, BOX)
    monkeypatch.setattr(ct, "clearance_batch", lambda *a, **k: 1 / 0)
    judged = []
    assert _spots(pink, tmap, BOX, judged_out=judged) == want and judged  # each judged spot once
    assert len(judged) == len({(s.xy, s.turn) for s in judged})


def _front_edge(x=0.25, y0=-0.70, y1=0.20, depth=0.075, step=0.003):
    """The table top's own front edge, face on to a scene camera that looks almost level across
    the table (flatbot's): a vertical face from the top down `depth`, densely seen."""
    ys, zs = np.meshgrid(np.arange(y0, y1, step), np.arange(TABLE_Z - depth, TABLE_Z - 0.004, step), indexing="ij")
    return np.c_[np.full(ys.size, x), ys.ravel(), zs.ravel()]


def test_the_tables_front_edge_is_never_taken_for_the_table(pink):
    """Flatbot 2026-11-04 12:40 and 12:42: the scene camera saw the thick table top's front edge
    face on and its top at a grazing angle. In the plane band the edge held more points than the
    top (3246 against 2393), the fit took it — 76 deg off level — and the map refused it: no
    map, and the lid went to the last resort. Only a level plane is fitted as the table now."""
    top = _table(holes=[BOX_AT], step=0.015)  # the top, sparse: seen edge on
    edge = _front_edge()
    pts = np.concatenate([top, edge, _block(*BOX_AT, TABLE_Z + 0.121)])
    band = pts[np.abs(pts[:, 2] - TABLE_Z) < ct.PLANE_BAND_M]
    assert len(edge) > len(top)
    # as it was: the plane with the most points is the edge's, and it is no table
    loose = ct.fit_plane(band, tol_m=0.008, iters=300, max_points=5000)
    assert abs(loose[0][2]) < ct.TABLE_LEVEL_NZ
    why = []
    tmap = ct.table_map([(pts, TABLE_Z)], BOX, why=why)
    assert tmap is not None and why == []
    X, Y = tmap.centres()
    at_box = (np.abs(X - BOX[0]) < 0.04) & (np.abs(Y - BOX[1]) < 0.04)
    assert np.nanmin(tmap.tall[at_box]) == pytest.approx(0.121, abs=0.02)  # heights from the top's plane
    clear_of_box = np.hypot(X - BOX[0], Y - BOX[1]) > 0.12
    on_table = (X > 0.30) & (X < 0.70) & (Y > -0.6) & (Y < 0.1) & clear_of_box
    assert not np.isfinite(tmap.tall[on_table]).any()  # the top is bare where nothing stands


def test_a_cloud_with_no_level_plane_has_no_map_and_says_why():
    why = []
    assert ct.table_map([(_front_edge(), TABLE_Z)], BOX, why=why) is None
    assert len(why) == 1 and why[0].startswith("no level plane among the")


# ---- on the table the cameras measured (off_table): owner 2026-11-17 ---------------------------


def _edge_map():
    """A table from x 0.64 out (its near edge there, the floor seen in front of it from x 0.40, nothing
    seen nearer the arm), a block standing on it at y -0.60..-0.48, the box at [0.78, -0.13]: 2026-11-17
    16:40's table as the wrist's survey saw it, in round numbers."""
    box = (0.78, -0.13)
    cloud = np.concatenate(
        [
            _table(0.64, 1.15, -0.64, 0.21, holes=[(0.70, 1.00, -0.60, -0.48)]),
            _flat(0.40, 0.64, -0.64, 0.21, TABLE_Z - 0.60),  # the floor, past the near edge
            _block(0.70, 1.00, -0.60, -0.48, TABLE_Z + 0.30),
        ]
    )
    return ct.table_map([(cloud, TABLE_Z)], box), box


def test_a_spot_in_front_of_the_tables_edge_is_not_on_the_table_whatever_room_it_reads(pink):
    """Flatbot 2026-11-17 16:40 (owner: "the arm dropped the lid off the table"): the wrist had measured
    the table over x 0.64..1.15, y -0.64..0.21; nothing read clear in the bench's reach band, the spot with
    "the most room" was [0.52, -0.42], and the lid was let go there, over the floor. A spot's room says how
    near things the hand comes; off_table says whether there is a table under the lid at all: not where the
    cameras saw nothing, nor past the edge, nor on what stands, the hand's parts included."""
    tmap, _box = _edge_map()
    lid_r, lid_h = 0.5 * pink.lid_dims[0], pink.lid_dims[2]
    extent = (0.64, 1.15, -0.64, 0.21)

    def off(xy, ext=None, turn=0.0):
        return ct.off_table(
            tmap, xy, yaw_about_world_z(pink.press_quat((xy[0], xy[1], TABLE_Z)), turn), lid_r, lid_h, ext
        )

    # the spot of 16:40: by the map (where it saw the table end, table_bounds, since 2026-12-04 the first asked
    # with no extent; the floor under it) and by the extent the fix measured
    assert "past where it may on the table the cameras measured (x 0.63..1.15" in off((0.52, -0.42))
    assert "past where it may on the table the cameras measured (x 0.64..1.15" in off((0.52, -0.42), extent)
    # where the cameras saw nothing: past where they saw the table end (UNSEEN_REFUSES off since 2026-12-04;
    # refused as unseen where it is on), and half over the edge
    assert "past where it may on the table the cameras measured" in off((0.30, -0.42))
    assert "past where it may" in off((0.61, -0.20)) and off((0.68, -0.20)) is not None
    # on what stands
    assert "on what stands there" in off((0.85, -0.54))
    # the lid on bare table, but the wrist camera (85 mm out along the hand's y: world +x at the press
    # attitude) turned a quarter over the block beside it, or a half turn out over the near edge
    assert any(
        "the wrist camera would come down on what stands there" in (off((0.85, y), turn=-math.pi / 2) or "")
        for y in np.arange(-0.42, -0.37, 0.002)
    )
    assert any(
        "the wrist camera would come down past the table" in (off((x, -0.20), turn=math.pi) or "")
        for x in np.arange(0.70, 0.76, 0.002)
    )
    # well on the table: the whole lid and the hand on cells seen at its height, inside the extent
    assert off((0.80, 0.08)) is None and off((0.80, 0.08), extent) is None
    # ... but not within the lid's half-width and TABLE_EDGE_M of the extent's side
    assert ct.TABLE_EDGE_M == pytest.approx(0.03)
    assert off((0.80, 0.21 - lid_r - 0.02), extent) is not None and off((0.80, 0.21 - lid_r - 0.04), extent) is None
    # no map: no camera measured the table there, whatever the extent says
    assert "no camera's map" in ct.off_table(
        None, (0.80, 0.08), pink.press_quat((0.80, 0.08, TABLE_Z)), lid_r, lid_h, extent
    )


def test_a_spot_that_reads_clear_is_on_the_table(pink, monkeypatch):
    """Every spot clear_spots finds with room is one off_table passes: its room is counted from what was
    not seen and what lies past the edge too. (2026-12-07: under the strict rule, unseen cells refusing. Under
    the owner's liberal spots of 2026-12-04 (UNSEEN_REFUSES off, 5200dcd) the room does not count what was not
    seen, and a spot near where the cameras saw the table end can read clear: off_table, asked of every spot
    (reach_lid_off.spot_candidates), refuses it by the map's own bounds, and for nothing else.)"""
    with monkeypatch.context() as strict:
        strict.setattr(ct, "UNSEEN_REFUSES", True)
        _every_clear_spot_is_on_the_table(pink)
    tmap, box = _edge_map()
    lid_r, lid_h = 0.5 * pink.lid_dims[0], pink.lid_dims[2]
    spots, why = _spots(pink, tmap, box, zone=(0.60, 0.80, -0.55, 0.30))
    assert spots and why is None
    for s in spots:
        quat = yaw_about_world_z(pink.press_quat((s.xy[0], s.xy[1], TABLE_Z)), s.turn)
        off = ct.off_table(tmap, s.xy, quat, lid_r, lid_h)
        assert off is None or "past where it may on the table the cameras measured" in off, (s, off)
        assert s.xy[0] - lid_r >= 0.64  # the whole lid behind the table's near edge


def _every_clear_spot_is_on_the_table(pink):
    tmap, box = _edge_map()
    lid_r, lid_h = 0.5 * pink.lid_dims[0], pink.lid_dims[2]
    spots, why = _spots(pink, tmap, box, zone=(0.60, 0.80, -0.55, 0.30))
    assert spots and why is None
    for s in spots:
        quat = yaw_about_world_z(pink.press_quat((s.xy[0], s.xy[1], TABLE_Z)), s.turn)
        assert ct.off_table(tmap, s.xy, quat, lid_r, lid_h) is None
        assert s.xy[0] - lid_r >= 0.64  # the whole lid behind the table's near edge


def test_the_measured_table_reaches_as_far_as_the_map_saw_it():
    """table_bounds: the box round every cell seen at the table's height or with something standing in it;
    what was seen past the edge (the floor) is not table. None with no map."""
    tmap, _box = _edge_map()
    x0, x1, y0, y1 = ct.table_bounds(tmap)
    assert x0 == pytest.approx(0.64, abs=0.021) and x1 == pytest.approx(1.15, abs=0.021)
    assert y0 == pytest.approx(-0.64, abs=0.021) and y1 == pytest.approx(0.21, abs=0.021)
    assert ct.table_bounds(None) is None


def test_the_places_of_the_measured_table_are_its_own_bare_cells_a_step_apart_and_inside_it():
    """table_places, where a lid is looked for once the spots round the box are used up (owner
    2026-11-19: "it should keep trying spots, assume tere will always be a spot for the lid"): the whole
    of the table the map measured, not only round the box — a lattice on the map's own cells, `step`
    apart, `inset` inside what it saw (and inside a given zone); never in front of the edge, where
    nothing was seen, or on what stands. None with no map."""
    tmap, box = _edge_map()
    lid_r = 0.0525
    inset = lid_r + ct.LID_CLEAR_M
    places = ct.table_places(tmap, ct.SPOT_APART_M, inset)
    assert len(places) > 100 and len(set(places)) == len(places)
    xs, ys = sorted({x for x, _y in places}), sorted({y for _x, y in places})
    assert min(b - a for a, b in zip(xs, xs[1:], strict=False)) == pytest.approx(ct.SPOT_APART_M)
    assert min(b - a for a, b in zip(ys, ys[1:], strict=False)) == pytest.approx(ct.SPOT_APART_M)
    x0, x1, y0, y1 = ct.table_bounds(tmap)
    for x, y in places:
        assert x0 + inset - 1e-9 <= x <= x1 - inset + 1e-9 and y0 + inset - 1e-9 <= y <= y1 - inset + 1e-9
        assert x > 0.64  # never in front of the table's near edge (the floor), nor where nothing was seen
        assert not (0.70 < x < 1.00 and -0.60 < y < -0.48)  # nor on the block
        i, j = int((x - tmap.x0) / tmap.cell), int((y - tmap.y0) / tmap.cell)
        assert tmap.seen[i, j] and not tmap.off[i, j] and not np.isfinite(tmap.tall[i, j])
    # the whole table: far past the ring round the box that clear_spots searches (SPOT_REACH_M)
    assert max(math.hypot(x - box[0], y - box[1]) for x, y in places) > 0.19 + ct.SPOT_REACH_M
    # inside a zone, where one is given (the extent the fix measured, inset)
    zone = (0.80, 1.00, -0.30, 0.10)
    inside = ct.table_places(tmap, ct.SPOT_APART_M, inset, within=zone)
    assert inside and set(inside) < set(places)
    assert all(zone[0] <= x <= zone[1] and zone[2] <= y <= zone[3] for x, y in inside)
    # a coarser step: fewer places, of the same lattice
    assert set(ct.table_places(tmap, 2 * ct.SPOT_APART_M, inset)) < set(places)
    assert ct.table_places(None, ct.SPOT_APART_M, inset) == []


def test_a_bodys_spheres_are_asked_of_what_stands_as_columns_from_the_table_up():
    """spheres_clearance: the least room any sphere of a body has from what the map shows standing —
    each standing cell a column, its whole cell from the table up to its height — negative inside one,
    with where that thing stands, how tall it is and which sphere. What a leaning hand is asked
    (reach_lid_off.hand_into_standing): HAND_PARTS' rectangles are a hand straight down, and a hand
    leaning 30 deg stood with its wrist through a 15 cm thing they did not reach (the review of
    2026-11-19)."""
    n, cell, table = 20, 0.02, -0.07
    bare = ct.TableMap(0.0, 0.0, cell, np.full((n, n), np.nan), np.ones((n, n), bool), np.zeros((n, n), bool), (0, 0))
    tall = bare.tall.copy()
    tall[10, 10] = 0.10  # one cell, 0.20-0.22 m each way, 100 mm tall
    tmap = dataclasses.replace(bare, tall=tall)
    at = lambda x, y, over: [[x, y, table + over]]  # noqa: E731
    assert ct.spheres_clearance(bare, at(0.21, 0.21, 0.05), [0.03], table) is None  # nothing stands
    assert ct.spheres_clearance(tmap, np.zeros((0, 3)), [], table) is None  # no sphere
    # beside it, under its top: from the cell's side, less the sphere
    room, where, how_tall, k = ct.spheres_clearance(tmap, at(0.30, 0.21, 0.05), [0.03], table)
    assert room == pytest.approx(0.08 - 0.03) and where == pytest.approx((0.21, 0.21))
    assert how_tall == pytest.approx(0.10) and k == 0
    # inside the column: negative by the sphere's radius; anywhere over the cell, not only its middle
    assert ct.spheres_clearance(tmap, at(0.21, 0.21, 0.05), [0.03], table)[0] == pytest.approx(-0.03)
    assert ct.spheres_clearance(tmap, at(0.219, 0.201, 0.099), [0.03], table)[0] == pytest.approx(-0.03)
    # over its top: straight up from it
    assert ct.spheres_clearance(tmap, at(0.21, 0.21, 0.16), [0.03], table)[0] == pytest.approx(0.06 - 0.03)
    # past its corner and over it: the distance to the top's corner
    room = ct.spheres_clearance(tmap, at(0.25, 0.25, 0.14), [0.01], table)[0]
    assert room == pytest.approx(math.sqrt(0.03**2 + 0.03**2 + 0.04**2) - 0.01)
    # the table the heights stand on: a table 30 mm higher, and the thing's top is 30 mm nearer
    assert ct.spheres_clearance(tmap, at(0.21, 0.21, 0.16), [0.03], table + 0.03)[0] == pytest.approx(0.0)
    # of several spheres and things the least, and which sphere it was
    tall[2, 2] = 0.30
    tmap = dataclasses.replace(bare, tall=tall)
    centres = at(0.30, 0.21, 0.05) + at(0.05, 0.09, 0.20) + at(0.35, 0.35, 0.40)
    room, where, how_tall, k = ct.spheres_clearance(tmap, centres, [0.03, 0.02, 0.05], table)
    assert (
        room == pytest.approx(0.03 - 0.02) and where == pytest.approx((0.05, 0.05)) and how_tall == pytest.approx(0.30)
    )
    assert k == 1
