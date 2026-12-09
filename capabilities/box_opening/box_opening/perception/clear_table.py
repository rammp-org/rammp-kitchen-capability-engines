"""Where on the table there is room for the lid: a top-down map of what the
scene camera sees standing around the box.

The lid used to go to a spot derived from the box alone — beside it, inside
the table the camera saw — and nothing asked what else stood there. Flatbot
2026-10-23 17:57 set it down on the front edge of a microwave 14 cm in front
of the box: the wrist camera, which rides 65 mm out along the hand's y
(world +x at the press attitude), came down on the microwave and broke. The
scene camera had the microwave in the middle of its frame.

From 14 cm above the table the scene camera sees the FRONT of whatever
stands on it well (the microwave: 34 cells, 26 points each, 83 % of them
standing) and the table itself poorly — at that grazing angle its points
are sparse and speckled. So the map answers what stands where and how tall,
not whether the table is flat. Heights are measured from the table plane
those same points show (fit_plane), not from the base frame's z: through
TF's mount the flatbot scene camera's table leans 6 deg, its far side 3-4
cm "below" the table.

What the camera could not see (behind the microwave, past its frame) is not
known to be clear, so nothing comes down there; past a table's edge it sees
the floor, so no lid goes down there.

And the map is what says where the table IS (off_table): the lid is let go
only where the cells under the whole of it are table the cameras measured
this run, whatever chose the spot. Flatbot 2026-11-17 16:40: nothing read
clear, the spot with "the most room" was taken, and it lay 12 cm in front of
the table's near edge, over cells no camera had seen; the lid was let go
over the floor.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from box_opening.constants import WRIST_NEAREST_M
from box_opening.geometry import ang_diff, yaw_about_world_z
from box_opening.perception.d405 import quat_to_mat
from box_opening.perception.planes import fit_plane
from box_opening.worlds import PLANNER_PADDING_M, SEEN_PREFIX

CELL_M = 0.02
MAP_R_M = 0.6  # the map holds what the scene camera sees this far around the box
MAP_PAD_M = 0.25  # ... on a grid this much wider, unseen: past its edge nothing is known
PLANE_BAND_M = 0.08  # the table plane is fitted to points this close to the table's height
# ... and only a plane this near level (its normal's |z|; 25.8 deg) is fitted as the table
# (planes.fit_plane's min_nz). Flatbot 2026-11-04 12:40 and 12:42: the scene camera looks almost
# level across the table and sees the thick top's front edge face on, the top at a grazing angle.
# In the band, the edge held more points than the top (3246 against 2393; 3322 against 2804), the
# fit took it (76 and 74 deg off level) and the map refused it: no map, the lid to the last resort
TABLE_LEVEL_NZ = 0.9
STANDS_M = 0.015  # a point this far above the table plane stands on it
OFF_M = 0.03  # ... and this far below it is past the table's edge
# a cell holds something only when enough of its points stand: a few
# flying pixels in a cell of table are speckle, not a thing
MIN_STANDING = 3
STANDING_FRAC = 0.25
# ... and a thing covers more than a cell or two: speckle comes in ones and
# twos (17:57: two "13 cm" cells of flying pixels off the microwave's dark
# door, 15 cm in front of it), the microwave covered 34
MIN_THING_CELLS = 3
MIN_SEEN_POINTS = 2
# A patch "below the table" that measured table (or what stands on it) encloses all round, and that is gone
# after this many 8-neighbour erosions (2: at most ~4 cells, 8 cm, across), is a camera's depth shadow behind
# what stands on the table, not its edge: an edge runs out to what the cameras did not see (the floor, past
# the map), and a lid laid across a slot that narrow rests on the table both sides of it. 2026-12-03, run
# 20261203-204746: the scene camera's shadow of the open box (19 cells, 2 erosions) beside it, which the held
# lid hid from the wrist's look, refused every spot on that side as "past the table's edge"; the real edges of
# that map all ran out to unseen cells. A sink is far wider than this.
SHADOW_EROSIONS = 2
# Whether a cell the cameras did not see refuses a spot: the lid over it (clearance, off_table), the hand's
# parts over it (clearance's and off_table's HAND_PARTS) and a place of the whole table on it (table_places).
# False since the owner's 2026-12-04 ("we need to be very liberal with where we can place the lid ... as long
# as the arm doesn't collide with anything"): the demo kitchen's counter is white and glossy, seen at a grazing
# angle, 66-77 % of it with depth and black holes beside the box. Runs 20261204-212019 and -212440 ended before
# the press with 370 and 244 spots "not on the table the cameras measured" (the first "[0.60, -0.02], the lid
# would lie on 16 cm2 the cameras did not see"). A hole in the counter's depth is no drop and no thing: a drop
# the cameras saw is `off`, a thing is `tall`, and both still refuse; where the cameras measured the counter
# to end still bounds every spot (off_table: the fix's extent, else table_bounds). True: as before.
UNSEEN_REFUSES = False

# What comes down with the lid, in the HAND frame (x the fingers' closing
# axis, y toward the wrist camera): each part a rectangle, the lowest it
# reaches above the fingertips, and how far it must miss anything (the
# scene camera's TF errs 1-2 cm away from the box it is corrected at, the
# map's cells are 2 cm). The lid is the model's disc below them, and needs
# the least: at the set-down's speed a lid brushing what stands beside it
# is harmless. The wrist camera needs the most — it is what broke. It is the
# OAK-D Pro (97 x 30 mm) TF mounts at +65 mm along hand y, its lens 116-123
# mm above the pads (TF said 116, the touch measured 123, 2026-10-23), its
# body a little lower toward the hand.
LID_CLEAR_M = 0.015
HAND_PARTS = (
    ("the fingers", (-0.055, 0.055), (-0.035, 0.035), 0.0, 0.02),  # the 2F-85 shut on the knob, and its body
    ("the wrist camera", (-0.05, 0.05), (0.0, 0.085), 0.10, 0.04),
)
CAMERA_PART = HAND_PARTS[1][0]  # (carry_clearance's `camera`)
UP_SLACK_M = 0.02  # a part clears a thing only by this much more than their heights say
ROOM_STEP_M = 0.01  # rooms this close are the same room ...
# ... and past this much, a spot the hand turns less to, nearer the box, is
# as good. A spot's room is what is left once every part has its own margin
# (LID_CLEAR_M, HAND_PARTS), and those margins already hold what the map
# gets wrong: the wrist camera's 40 mm is the scene camera's 2 cm of TF
# error and a 2 cm cell. One cell (CELL_M) more than they ask is enough;
# more guards again against what they already guard against. It was 0.05:
# 2026-10-29 12:02 took a spot with 46 mm to spare that the hand turned 91
# deg to, and joint_7 turned 151 deg, 6.0 s of the 7.8 s carry. Rooms are
# counted to the nearest ROOM_STEP_M, so 15 mm counts as enough.
ENOUGH_M = 0.02
SPOT_STEP_M = 0.02
SPOT_REACH_M = 0.20  # spots are sought at most this much farther from the box than the nearest allowed
SPOT_APART_M = 0.04  # the spots offered are at least this far apart
MAX_SPOTS = 8
# the hand may come down turned about its own axis, the lid with it (a
# round lid does not care; a square one lands square): joint_7 is
# continuous, and turned a quarter the wrist camera faces along the table's
# open band instead of into what stands across it (17:57: 31 mm of room
# turned, 20 mm not)
TURNS = (0.0, math.pi / 2, -math.pi / 2, math.pi)
# the hand's rotations this close are the same rotation, and the spot
# nearer the box is as good: the planner's choice of arm turns joint_7 more
# than that past the hand's own rotation (12:02: 151 deg for 91)
ROTATION_STEP_RAD = math.radians(10.0)


@dataclass(frozen=True)
class TableMap:
    """What stands on the table, on a CELL_M grid in the base frame."""

    x0: float  # the grid's corner
    y0: float
    cell: float
    tall: np.ndarray  # (nx, ny): the height above the table of what stands in a cell; nan where nothing does
    seen: np.ndarray  # (nx, ny) bool: the camera saw into the cell
    off: np.ndarray  # (nx, ny) bool: what it saw there is below the table — past its edge
    box_xy: tuple  # where the box stands

    def centres(self):
        nx, ny = self.tall.shape
        xs = self.x0 + (np.arange(nx) + 0.5) * self.cell
        ys = self.y0 + (np.arange(ny) + 0.5) * self.cell
        return np.meshgrid(xs, ys, indexing="ij")

    def standing(self):
        """(n, 3): every cell something stands in, as x, y and its height."""
        X, Y = self.centres()
        on = np.isfinite(self.tall)
        return np.stack([X[on], Y[on], self.tall[on]], -1)


def _neighbours(mask):
    """How many of each cell's 8 neighbours are set."""
    p = np.pad(mask.astype(np.int16), 1)
    n = np.zeros(mask.shape, np.int16)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            if a or b:
                n += p[1 + a : p.shape[0] - 1 + a, 1 + b : p.shape[1] - 1 + b]
    return n


def _groups(mask):
    """The 8-connected groups of `mask`, each a list of its (i, j) cells."""
    todo = mask.copy()
    for i, j in zip(*np.nonzero(mask), strict=False):
        if not todo[i, j]:
            continue
        group, stack = [], [(i, j)]
        todo[i, j] = False
        while stack:
            a, b = stack.pop()
            group.append((a, b))
            for u in (a - 1, a, a + 1):
                for v in (b - 1, b, b + 1):
                    if 0 <= u < mask.shape[0] and 0 <= v < mask.shape[1] and todo[u, v]:
                        todo[u, v] = False
                        stack.append((u, v))
        yield group


def _small_things(mask, min_cells):
    """The 8-connected groups of `mask` smaller than min_cells, as a mask."""
    out = np.zeros_like(mask)
    for group in _groups(mask):
        if len(group) < min_cells:
            out[tuple(np.array(group).T)] = True
    return out


def _shadows(off, around, erosions=SHADOW_EROSIONS):
    """The 8-connected groups of `off` (below the table) that `around` (measured table, or what stands on it)
    encloses (no cell on the map's border, every cell round them in `around`) and that `erosions` 8-neighbour
    erosions take away: a camera's depth shadow inside the table, not its edge (SHADOW_EROSIONS), as a mask."""
    out = np.zeros_like(off)
    n0, n1 = off.shape
    for group in _groups(off):
        g = np.zeros_like(off)
        g[tuple(np.array(group).T)] = True
        rows, cols = np.nonzero(g)
        if rows.min() == 0 or cols.min() == 0 or rows.max() == n0 - 1 or cols.max() == n1 - 1:
            continue
        ring = (_neighbours(g) > 0) & ~g
        if not around[ring].all():
            continue
        left = g
        for _ in range(erosions):
            left = left & (_neighbours(left) == 8)
        if not left.any():
            out |= g
    return out


def _heights(pts, table_z, box_xy, radius, why=None):
    """(points within `radius` of the box, their heights above the table
    plane they show), or None when they show none — said in `why` (a list).
    Only a level plane (TABLE_LEVEL_NZ) is fitted: a vertical surface in the
    band (the table's own front edge) is never taken for the table."""
    pts = np.asarray(pts, float)
    pts = pts[np.hypot(pts[:, 0] - box_xy[0], pts[:, 1] - box_xy[1]) < radius]
    band = pts[np.abs(pts[:, 2] - float(table_z)) < PLANE_BAND_M]
    fit = fit_plane(band, tol_m=0.008, iters=300, max_points=5000, min_nz=TABLE_LEVEL_NZ) if len(band) >= 3 else None
    if fit is None or abs(fit[0][2]) < TABLE_LEVEL_NZ:
        if why is not None:
            why.append(
                "no level plane among the %d points within %.0f mm of the table's height, %.1f m round the box"
                % (len(band), 1000 * PLANE_BAND_M, radius)
            )
        return None
    normal, centroid, _frac = fit
    normal = normal if normal[2] > 0 else -normal
    return pts, (pts - centroid) @ normal


def table_map(clouds, box_xy, radius=MAP_R_M, cell=CELL_M, why=None):
    """The TableMap of `clouds` — [(points in the base frame, the table
    height they were measured on), ...]: the scene camera's, and the wrist
    camera's when it looked down at staging — within `radius` of the box,
    or None when none shows a table plane. Each cloud's heights are its
    own table plane's (each camera's mount errs its own way); their points
    pool, so a cell the wrist saw bare from above outvotes the speckle the
    scene camera saw there edge-on."""
    cx, cy = float(box_xy[0]), float(box_xy[1])
    x0, y0 = cx - radius - MAP_PAD_M, cy - radius - MAP_PAD_M
    n = int(math.ceil(2 * (radius + MAP_PAD_M) / cell))
    count, n_up, n_off = (np.zeros(n * n, np.int64) for _ in range(3))
    top = np.full(n * n, -np.inf)
    shown = False
    for pts, table_z in clouds:
        got = None if pts is None else _heights(pts, table_z, (cx, cy), radius, why)
        if got is None:
            continue
        shown = True
        pts, h = got
        ix = np.floor((pts[:, 0] - x0) / cell).astype(int)
        iy = np.floor((pts[:, 1] - y0) / cell).astype(int)
        ok = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        flat, h = ix[ok] * n + iy[ok], h[ok]
        up = h > STANDS_M
        count += np.bincount(flat, minlength=n * n)
        n_up += np.bincount(flat[up], minlength=n * n)
        n_off += np.bincount(flat[h < -OFF_M], minlength=n * n)
        np.maximum.at(top, flat[up], h[up])
    if not shown:
        return None
    count, n_up, n_off, top = (a.reshape(n, n) for a in (count, n_up, n_off, top))
    stands = (n_up >= MIN_STANDING) & (n_up >= STANDING_FRAC * count)
    stands &= ~_small_things(stands, MIN_THING_CELLS)
    seen = count >= MIN_SEEN_POINTS
    seen |= _neighbours(seen) >= 5  # a hole in what it saw, not a place it could not see
    off = ~stands & (2 * n_off > count) & (count >= MIN_SEEN_POINTS)
    off &= ~_small_things(off, MIN_THING_CELLS)  # an edge runs along the table, it is not a speck
    off &= ~_shadows(off, seen | stands)  # ... and runs out to what was not seen: a shadow inside it is not one
    return TableMap(
        x0=x0, y0=y0, cell=cell, tall=np.where(stands, top, np.nan), seen=seen | stands, off=off, box_xy=(cx, cy)
    )


def _hand_axes(quat):
    """The hand's x and y axes in the base frame's xy, at a top-down attitude."""
    r = quat_to_mat(*quat)
    return r[:2, 0], r[:2, 1]


def hand_yaw(quat):
    """Which way the hand at `quat` faces about the vertical: the heading
    of its x axis (the fingers' closing axis) in the base frame, rad.
    That axis stays level when the reach-out leans the hand back
    (reach_press.reach_quat leans it about that axis)."""
    x, _y = _hand_axes(quat)
    return math.atan2(float(x[1]), float(x[0]))


def _to_square(d, half):
    """Distance from a point to a cell, from the point's offset to its centre."""
    return np.maximum(np.abs(d) - half, 0.0)


def clearance(tmap, xy, quat, lid_r, tips_h, near_m=0.25):
    """(metres, what): the room the hand coming straight down to `xy` has
    past what each part needs (LID_CLEAR_M, HAND_PARTS) from everything the
    map knows stands there or could not see, and the part with the least —
    the lid's disc (`lid_r`, its underside on the table) or one of
    HAND_PARTS, the fingertips `tips_h` above the table. Negative when a
    part comes nearer anything than it may."""
    sx, sy = float(xy[0]), float(xy[1])
    c = tmap.cell
    nx, ny = tmap.tall.shape
    i0, i1 = max(0, int((sx - near_m - tmap.x0) / c)), min(nx, int((sx + near_m - tmap.x0) / c) + 1)
    j0, j1 = max(0, int((sy - near_m - tmap.y0) / c)), min(ny, int((sy + near_m - tmap.y0) / c) + 1)
    dx, dy = np.meshgrid(
        tmap.x0 + (np.arange(i0, i1) + 0.5) * c - sx, tmap.y0 + (np.arange(j0, j1) + 0.5) * c - sy, indexing="ij"
    )
    win = (slice(i0, i1), slice(j0, j1))
    tall, seen, off = np.nan_to_num(tmap.tall[win], nan=-1.0), tmap.seen[win], tmap.off[win]
    half = 0.5 * c
    best, what = near_m, None
    unseen = ~seen if UNSEEN_REFUSES else np.zeros_like(seen)
    lid = (tall > 0.0) | unseen | off
    if lid.any():
        d = float(np.min(np.hypot(_to_square(dx, half), _to_square(dy, half))[lid])) - float(lid_r) - LID_CLEAR_M
        if d < best:
            best, what = d, "the lid"
    ax, ay = _hand_axes(quat)
    hx, hy = dx * ax[0] + dy * ax[1], dx * ay[0] + dy * ay[1]
    for name, (xa, xb), (ya, yb), bottom, need in HAND_PARTS:
        hits = (tall > float(tips_h) + bottom - UP_SLACK_M) | unseen
        if not hits.any():
            continue
        gx = np.maximum(np.maximum(xa - hx, hx - xb) - half, 0.0)
        gy = np.maximum(np.maximum(ya - hy, hy - yb) - half, 0.0)
        d = float(np.min(np.hypot(gx, gy)[hits])) - need
        if d < best:
            best, what = d, name
    return best, what


def _carry_parts(lid_r, tips_h, lid_h, camera=True):
    """carry_clearance's parts: (name, the disc's radius, its bottom over the table) — the lid's, then
    HAND_PARTS' each turned every way. `camera` False: the wrist camera left out — its caller asks it at
    its real place along the real path (reach_lid_off.camera_on_path: the body model's own spheres of it),
    and the disc of a hand that may turn any way is no measure of a hand whose turn is known all along that
    path (owner 2026-12-03: the wrist camera toward the bowl at the set-down, the hand turning to it on the
    carry since 2026-12-04; run 20261203-204746 refused every carry with that disc 100 mm from a 0.6 m
    cabinet beside the box, the camera over the box's middle)."""
    parts = [("the lid", float(lid_r) + LID_CLEAR_M, float(tips_h) - float(lid_h))]
    for name, (xa, xb), (ya, yb), bottom, need in HAND_PARTS:
        if camera or name != CAMERA_PART:
            parts.append((name, math.hypot(max(-xa, xb), max(-ya, yb)) + need, float(tips_h) + bottom))
    return parts


def carry_clearance(tmap, start_xy, end_xy, lid_r, tips_h, lid_h, camera=True):
    """(metres, what, where): the room, as clearance() says it, the hand
    carrying the lid from above the box to above the spot has — the
    fingertips `tips_h` up, the lid hanging `lid_h` below them — from what
    stands taller than it flies. The hand may turn on the way, so each part
    is the disc it sweeps turning (`camera` False: the wrist camera's left
    out, _carry_parts). Only what stands is in its way up there: an unseen
    cell is the far side of something seen."""
    st = tmap.standing()
    a, b = np.asarray(start_xy, float)[:2], np.asarray(end_xy, float)[:2]
    worst = (float("inf"), None, None)
    if not len(st):
        return worst
    half = 0.5 * tmap.cell
    parts = _carry_parts(lid_r, tips_h, lid_h, camera)
    steps = max(1, int(math.ceil(np.linalg.norm(b - a) / tmap.cell)))
    for t in np.linspace(0.0, 1.0, steps + 1):
        p = a + t * (b - a)
        d = np.hypot(_to_square(st[:, 0] - p[0], half), _to_square(st[:, 1] - p[1], half))
        for name, r, bottom in parts:
            hits = st[:, 2] > bottom - UP_SLACK_M
            if hits.any():
                c = float(np.min(d[hits])) - r
                if c < worst[0]:
                    worst = (c, name, (float(p[0]), float(p[1])))
    return worst


# The lid is let go only on table the cameras measured this run (owner 2026-11-17: "the first run,
# the arm dropped the lid off the table"). Run 16:40 that day: the wrist had measured the table over
# x 0.64..1.15, y -0.64..0.21; the search for a clear spot looked in x 0.28..0.65 (press_demo's reach
# band of the bench), found none, and the spot with "the most room" was [0.52, -0.42]: 12 cm in front
# of the table's near edge, every cell under it unseen. A spot's ROOM says how near anything the hand
# comes; whether there is a table under the lid at all is asked here, of every spot, whatever tier
# chose it (reach_lid_off.spot_candidates):
#  - the whole lid, its rim LID_CLEAR_M more, on cells the map saw at the table's height: none of
#    them unseen, past the edge (TableMap.off) or under something that stands;
#  - what the hand brings down (HAND_PARTS, each part's own rectangle) over cells the map saw and
#    not past the edge, and on nothing taller than that part comes down to: the wrist camera never
#    over the floor or a thing, whatever margin a tier gives up;
#  - where the fix measured the table's extent, the lid's rim TABLE_EDGE_M inside it and the hand
#    inside it (press_demo.DROP_EDGE_M's 30 mm: the extent is the fix's own, a rectangle round its
#    table points, and may be one the scene camera assumed for want of points: never enough alone).
# No map: no camera measured the table where the lid would lie, and nothing is let go there.
TABLE_EDGE_M = 0.03


def off_table(tmap, xy, quat, lid_r, tips_h, extent=None, hand_xy=None):
    """Why the lid let go at `xy` would not rest on table the cameras measured this run, or None
    where it would (the comment above): the lid's disc (`lid_r`) at `xy`, the hand at `quat` with
    its tool over `hand_xy` (None: over `xy`; a leaning hand stands a little back from the lid's
    middle), the fingertips `tips_h` above the table; `extent` (x0, x1, y0, y1) the table as the
    fix measured it, or None. `tmap` None: no map, and that is why. Cells the cameras did not see
    refuse nothing where UNSEEN_REFUSES is off; then, with no `extent`, how far the map saw the table
    (table_bounds) bounds the lid and the hand as a measured extent does."""
    sx, sy = float(xy[0]), float(xy[1])
    px, py = (sx, sy) if hand_xy is None else (float(hand_xy[0]), float(hand_xy[1]))
    if tmap is None:
        return "no camera's map shows the table there"
    ax, ay = _hand_axes(quat)
    if extent is None and not UNSEEN_REFUSES:
        extent = table_bounds(tmap)
    if extent is not None:
        x0, x1, y0, y1 = (float(v) for v in extent)
        inset = float(lid_r) + TABLE_EDGE_M
        past = max(x0 + inset - sx, sx - (x1 - inset), y0 + inset - sy, sy - (y1 - inset))
        if past > 1e-9:
            return (
                "the lid would lie %.0f mm past where it may on the table the cameras measured (x %.2f..%.2f, y "
                "%.2f..%.2f, its rim %.0f mm inside)" % (1000 * past, x0, x1, y0, y1, 1000 * TABLE_EDGE_M)
            )
        for name, (xa, xb), (ya, yb), _bottom, _need in HAND_PARTS:
            for hx, hy in ((xa, ya), (xa, yb), (xb, ya), (xb, yb)):
                cx, cy = px + hx * ax[0] + hy * ay[0], py + hx * ax[1] + hy * ay[1]
                if not (x0 - 1e-9 <= cx <= x1 + 1e-9 and y0 - 1e-9 <= cy <= y1 + 1e-9):
                    return "%s would come down past the table the cameras measured (x %.2f..%.2f, y %.2f..%.2f)" % (
                        name,
                        x0,
                        x1,
                        y0,
                        y1,
                    )
    c = tmap.cell
    nx, ny = tmap.tall.shape
    half = 0.5 * c
    near = float(lid_r) + LID_CLEAR_M + 0.12  # past the lid's rim and the hand's farthest corner (99 mm)
    i0 = max(0, int(math.floor((min(sx, px) - near - tmap.x0) / c)))
    i1 = min(nx, int(math.floor((max(sx, px) + near - tmap.x0) / c)) + 1)
    j0 = max(0, int(math.floor((min(sy, py) - near - tmap.y0) / c)))
    j1 = min(ny, int(math.floor((max(sy, py) + near - tmap.y0) / c)) + 1)
    xs = tmap.x0 + (np.arange(i0, i1) + 0.5) * c
    ys = tmap.y0 + (np.arange(j0, j1) + 0.5) * c
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    win = (slice(i0, i1), slice(j0, j1))
    tall, seen, off = np.nan_to_num(tmap.tall[win], nan=-1.0), tmap.seen[win], tmap.off[win]
    reach = float(lid_r) + LID_CLEAR_M
    # the map's own end is the end of what it saw
    if sx - reach < tmap.x0 or sx + reach > tmap.x0 + nx * c or sy - reach < tmap.y0 or sy + reach > tmap.y0 + ny * c:
        return "the lid would lie past the end of the cameras' map of the table"
    under = np.hypot(_to_square(X - sx, half), _to_square(Y - sy, half)) < reach
    for bad, what in (
        (~seen if UNSEEN_REFUSES else np.zeros_like(seen), "on %d cm2 the cameras did not see"),
        (off, "past the table's edge (%d cm2 of what the cameras saw under it is below the table)"),
        (tall > 0.0, "on what stands there (%d cm2 of it)"),
    ):
        n = int((under & bad).sum())
        if n:
            return "the lid would lie " + what % round(n * c * c * 1e4)
    dx, dy = X - px, Y - py
    hx, hy = dx * ax[0] + dy * ax[1], dx * ay[0] + dy * ay[1]
    for name, (xa, xb), (ya, yb), bottom, _need in HAND_PARTS:
        over = (np.maximum(xa - hx, hx - xb) < half) & (np.maximum(ya - hy, hy - yb) < half)
        if (over & ((~seen if UNSEEN_REFUSES else False) | off)).any():
            return "%s would come down past the table the cameras measured (unseen, or past its edge)" % name
        hit = over & (tall > float(tips_h) + bottom - UP_SLACK_M)
        if hit.any():
            return "%s would come down on what stands there (%.0f mm tall)" % (name, 1000 * float(tall[hit].max()))
    return None


def table_bounds(tmap):
    """(x0, x1, y0, y1): the box round every cell `tmap` saw at the table's height or with
    something standing in it (seen, not past the edge), or None where it saw none: how far the
    table the cameras measured reaches, for where a spot is looked for (reach_lid_off.spot_zone)."""
    if tmap is None:
        return None
    on = tmap.seen & ~tmap.off
    if not on.any():
        return None
    i, j = np.nonzero(on)
    c = tmap.cell
    return (
        float(tmap.x0 + i.min() * c),
        float(tmap.x0 + (i.max() + 1) * c),
        float(tmap.y0 + j.min() * c),
        float(tmap.y0 + (j.max() + 1) * c),
    )


def spheres_clearance(tmap, centres, radii, table_z):
    """(metres, (x, y), tall, k): the least room any of the spheres has from what `tmap` shows
    standing, or None where nothing stands (or there is no sphere). Each sphere (`centres` (n, 3)
    in the base frame, `radii` (n,)) against each standing thing as the map has it — its whole
    cell, a column from the table at `table_z` up to its height: the distance from the sphere's
    surface to that column, negative inside it. With it: where the thing stands, how tall, and
    which sphere. For a body that is not a hand straight down (HAND_PARTS' rectangles are): the
    leaning hand and wrist of a set-down, as the arm's own body model has them
    (reach_lid_off.hand_into_standing)."""
    st = tmap.standing()
    C = np.asarray(centres, float).reshape(-1, 3)
    r = np.asarray(radii, float).reshape(-1)
    if not len(st) or not len(C):
        return None
    half = 0.5 * tmap.cell
    dx = _to_square(st[None, :, 0] - C[:, None, 0], half)
    dy = _to_square(st[None, :, 1] - C[:, None, 1], half)
    dz = np.maximum((C[:, None, 2] - float(table_z)) - st[None, :, 2], 0.0)  # over the thing's top: how far
    d = np.sqrt(dx * dx + dy * dy + dz * dz) - r[:, None]
    k, j = np.unravel_index(int(np.argmin(d)), d.shape)
    return float(d[k, j]), (float(st[j, 0]), float(st[j, 1])), float(st[j, 2]), int(k)


def table_places(tmap, step, inset, within=None):
    """[(x, y)]: every place on the table `tmap` measured, `step` apart — the points of a lattice over
    table_bounds, `inset` inside it (and inside `within`, (x0, x1, y0, y1), where given), whose own
    cell the map saw at the table's height with nothing standing in it. Where a lid may be looked for
    once the spots round the box are used up (reach_lid_off.wider_candidates, owner 2026-11-19: "it
    should keep trying spots, assume tere will always be a spot for the lid"): clear_spots looks no
    further than SPOT_REACH_M past the nearest a spot may lie to the box. A place here is only where
    to ask: whether the whole lid and the hand have measured table under them is off_table's, of each.
    The lattice stands on the map's own cell centres, so the same map gives the same places."""
    seen = table_bounds(tmap)
    if seen is None:
        return []
    x0, x1, y0, y1 = seen[0] + inset, seen[1] - inset, seen[2] + inset, seen[3] - inset
    if within is not None:
        x0, x1, y0, y1 = (
            max(x0, float(within[0])),
            min(x1, float(within[1])),
            max(y0, float(within[2])),
            min(y1, float(within[3])),
        )
    c = tmap.cell
    every = max(1, int(round(float(step) / c)))
    nx, ny = tmap.tall.shape
    bare = (tmap.seen | (not UNSEEN_REFUSES)) & ~tmap.off & ~np.isfinite(tmap.tall)
    out = []
    for i in range(0, nx, every):
        x = tmap.x0 + (i + 0.5) * c
        if not x0 - 1e-9 <= x <= x1 + 1e-9:
            continue
        for j in range(0, ny, every):
            y = tmap.y0 + (j + 0.5) * c
            if y0 - 1e-9 <= y <= y1 + 1e-9 and bare[i, j]:
                out.append((float(x), float(y)))
    return out


# Whether clear_spots judges its spots in batches (clearance_batch): the
# same answers as one by one, several times faster
BATCHED_SPOTS = True
BATCH_SPOTS = 256  # spot-turns judged in one batch (~1.5 MB per window array)


def clearance_batch(tmap, xys, quats, lid_r, tips_h, near_m=0.25, batch=None):
    """[clearance(tmap, xy, quat, lid_r, tips_h, near_m) for each xy, quat]:
    the same arithmetic on the same cells, every spot's window at once —
    each window clipped to the map where clearance clips it, the cells
    past it masked — so the same floats come out."""
    n = len(xys)
    if not n:
        return []
    batch = int(batch or BATCH_SPOTS)
    c = tmap.cell
    nx, ny = tmap.tall.shape
    half = 0.5 * c
    tall_all = np.nan_to_num(tmap.tall, nan=-1.0)
    seen_all, off_all = tmap.seen, tmap.off
    w = int(2 * near_m / c) + 3  # cells a window spans at most
    out = []
    for b0 in range(0, n, batch):
        part = range(b0, min(n, b0 + batch))
        sx = np.array([float(xys[k][0]) for k in part])
        sy = np.array([float(xys[k][1]) for k in part])
        i0 = np.array([max(0, int((x - near_m - tmap.x0) / c)) for x in sx])
        i1 = np.array([min(nx, int((x + near_m - tmap.x0) / c) + 1) for x in sx])
        j0 = np.array([max(0, int((y - near_m - tmap.y0) / c)) for y in sy])
        j1 = np.array([min(ny, int((y + near_m - tmap.y0) / c) + 1) for y in sy])
        ii = i0[:, None] + np.arange(w)[None, :]
        jj = j0[:, None] + np.arange(w)[None, :]
        ok = (ii < i1[:, None])[:, :, None] & (jj < j1[:, None])[:, None, :]
        ic, jc = np.minimum(ii, nx - 1), np.minimum(jj, ny - 1)
        tall = tall_all[ic[:, :, None], jc[:, None, :]]
        seen = seen_all[ic[:, :, None], jc[:, None, :]]
        off = off_all[ic[:, :, None], jc[:, None, :]]
        # as clearance's meshgrid: tmap.x0 + (i + 0.5) * c - sx, cell by cell
        dx = ((tmap.x0 + (ii + 0.5) * c) - sx[:, None])[:, :, None]
        dy = ((tmap.y0 + (jj + 0.5) * c) - sy[:, None])[:, None, :]
        unseen = ~seen if UNSEEN_REFUSES else np.zeros_like(seen)
        lid_d = np.where(
            ok & ((tall > 0.0) | unseen | off), np.hypot(_to_square(dx, half), _to_square(dy, half)), np.inf
        )
        lid_min = lid_d.reshape(len(sx), -1).min(axis=1)
        axes = [_hand_axes(quats[k]) for k in part]
        ax0 = np.array([a[0][0] for a in axes])[:, None, None]
        ax1 = np.array([a[0][1] for a in axes])[:, None, None]
        ay0 = np.array([a[1][0] for a in axes])[:, None, None]
        ay1 = np.array([a[1][1] for a in axes])[:, None, None]
        hx, hy = dx * ax0 + dy * ax1, dx * ay0 + dy * ay1
        parts = []
        for name, (xa, xb), (ya, yb), bottom, need in HAND_PARTS:
            hits = ok & ((tall > float(tips_h) + bottom - UP_SLACK_M) | unseen)
            gx = np.maximum(np.maximum(xa - hx, hx - xb) - half, 0.0)
            gy = np.maximum(np.maximum(ya - hy, hy - yb) - half, 0.0)
            d = np.where(hits, np.hypot(gx, gy), np.inf).reshape(len(sx), -1).min(axis=1)
            parts.append((name, d, need))
        for k in range(len(sx)):
            best, what = near_m, None
            if np.isfinite(lid_min[k]):
                d = float(lid_min[k]) - float(lid_r) - LID_CLEAR_M
                if d < best:
                    best, what = d, "the lid"
            for name, d_all, need in parts:
                if not np.isfinite(d_all[k]):
                    continue
                d = float(d_all[k]) - need
                if d < best:
                    best, what = d, name
            out.append((best, what))
    return out


def carry_clearance_fast(tmap, start_xy, end_xy, lid_r, tips_h, lid_h, camera=True):
    """carry_clearance, every step of the carry at once: the same floats,
    the first of the least kept as its loop keeps it."""
    st = tmap.standing()
    a, b = np.asarray(start_xy, float)[:2], np.asarray(end_xy, float)[:2]
    worst = (float("inf"), None, None)
    if not len(st):
        return worst
    half = 0.5 * tmap.cell
    parts = _carry_parts(lid_r, tips_h, lid_h, camera)
    steps = max(1, int(math.ceil(np.linalg.norm(b - a) / tmap.cell)))
    ts = np.linspace(0.0, 1.0, steps + 1)
    p = np.stack([a + t * (b - a) for t in ts])  # as the loop's a + t * (b - a), step by step
    d = np.hypot(_to_square(st[None, :, 0] - p[:, 0:1], half), _to_square(st[None, :, 1] - p[:, 1:2], half))
    table = np.full((len(ts), len(parts)), np.inf)
    for k, (_name, r, bottom) in enumerate(parts):
        hits = st[:, 2] > bottom - UP_SLACK_M
        if hits.any():
            table[:, k] = d[:, hits].min(axis=1) - r
    if not np.isfinite(table).any():
        return worst
    flat = int(np.argmin(table))  # the first least, steps then parts, as the loop finds it
    t_i, k = divmod(flat, len(parts))
    if not float(table[t_i, k]) < worst[0]:
        return worst
    return float(table[t_i, k]), parts[k][0], (float(p[t_i][0]), float(p[t_i][1]))


@dataclass(frozen=True)
class Spot:
    xy: tuple
    turn: float  # the hand's turn about its axis from the press attitude, rad
    room_m: float  # the room the set-down and the carry have past what each part needs
    what: str  # the part that comes nearest
    rotation: float  # how far the hand turns about the vertical from where it holds the lid to here, rad (-pi, pi]


def _rank(s):
    """A clear Spot's rank, the best least: its room (ROOM_STEP_M apart,
    no more than ENOUGH_M counted), then how far the hand turns to it
    (ROTATION_STEP_RAD apart)."""
    return -round(min(s.room_m, ENOUGH_M) / ROOM_STEP_M), round(abs(s.rotation) / ROTATION_STEP_RAD)


def clear_spots(
    tmap,
    box_xy,
    zone,
    min_from_box,
    quat_at,
    lid_r,
    tips_h,
    carry_tips_h,
    lid_h,
    step=SPOT_STEP_M,
    judged_out=None,
    hand_at=None,
    cache=None,
    turn_at=None,
    carry_camera=True,
):
    """_clear_spots_loop's spots and why, judged in batches (clearance_batch,
    carry_clearance_fast): the same spots, rooms, turns, rotations, why,
    judged list and cache — 2 932 clearance() calls on a map became 13
    batched ones (median 0.63 -> 0.18 s offline; the lid-room thread took
    4.9-8.2 s on the robot, late for the grip's lookahead in 4 of 7 runs).
    The loop itself, should the batches fail."""
    args = (tmap, box_xy, zone, min_from_box, quat_at, lid_r, tips_h, carry_tips_h, lid_h)
    kw = dict(
        step=step, judged_out=judged_out, hand_at=hand_at, cache=cache, turn_at=turn_at, carry_camera=carry_camera
    )
    if BATCHED_SPOTS:
        mark = None if judged_out is None else len(judged_out)
        try:
            return _clear_spots(*args, batched=True, **kw)
        except Exception as e:  # noqa: BLE001 - the loop judges alike, only slower
            from box_opening import LOGGER as log

            log.info("[clear_table] the batched spot judging failed (%s): judging spot by spot" % e)
            if judged_out is not None:
                del judged_out[mark:]
    return _clear_spots(*args, batched=False, **kw)


def _clear_spots_loop(*args, **kw):
    """clear_spots as it judged every spot before batching (its tests'
    reference)."""
    return _clear_spots(*args, batched=False, **kw)


def _clear_spots(
    tmap,
    box_xy,
    zone,
    min_from_box,
    quat_at,
    lid_r,
    tips_h,
    carry_tips_h,
    lid_h,
    step=SPOT_STEP_M,
    judged_out=None,
    hand_at=None,
    cache=None,
    batched=False,
    turn_at=None,
    carry_camera=True,
):
    """(spots, why): every spot in `zone` (x0, x1, y0, y1) at least
    `min_from_box` from the box, and at most SPOT_REACH_M more, where the
    hand comes down, at one of TURNS,
    and carries there with room for every part (clearance) — the roomiest
    first, then (past ENOUGH_M) the one the hand turns least to and nearest
    the box — at most MAX_SPOTS, SPOT_APART_M apart. `quat_at(xy)` is the
    press attitude there. `hand_at` is which way the hand holding the lid
    faces (hand_yaw), and each Spot's `rotation` how far it turns from
    there to come down at the spot; None: the press attitude at the box,
    so the turn alone. Each spot keeps the turn that ranks best there.
    `why` says, when there is none, what was in the way.

    The spots are judged `step` apart, and again half a step around each
    that came within a step of clear: a spot's room changes no faster than
    it moves, and the one clear spot beside the 17:57 box fell between the
    coarse grid's points. `judged_out`, a list, receives every Spot judged
    (tasks/lid_room_view draws them). `cache`, a dict, keeps each spot's
    room at each turn and on the carry (clearance, carry_clearance): the
    same map judged again — the hand facing another way (`hand_at`) — takes
    them from it, only the ranking left to do.

    `turn_at(xy)`: the one turn the hand comes down at there, judged alone
    in place of TURNS (reach_lid_off.bowl_turn: the wrist camera toward the
    bowl, owner 2026-12-03); `carry_camera` False: the carry's room is the
    lid's and the fingers' alone (carry_clearance's `camera`)."""
    bx, by = float(box_xy[0]), float(box_xy[1])
    x0, x1, y0, y1 = zone
    held = hand_yaw(quat_at((bx, by))) if hand_at is None else float(hand_at)
    judged = {}

    def turns_at(sx, sy):
        return TURNS if turn_at is None else (float(turn_at((sx, sy))),)

    def inside(sx, sy):
        return (x0 - 1e-9 <= sx <= x1 + 1e-9 and y0 - 1e-9 <= sy <= y1 + 1e-9) and (
            min_from_box <= math.hypot(sx - bx, sy - by) <= min_from_box + SPOT_REACH_M
        )

    def judge_many(points):
        """judge() of each of `points` in turn, its spot-turns' clearances
        not in `cache` judged in one batch first (batched) — the dict and
        the cache filled in the order judge() one by one fills them."""
        todo, seen_keys = [], set()
        for sx, sy in points:
            key = (round(sx, 4), round(sy, 4))
            if key in judged or key in seen_keys:
                continue
            seen_keys.add(key)
            todo.append((sx, sy, key))
        rooms = {}
        if batched:
            ask = []
            for sx, sy, key in todo:
                turns = [t for t in turns_at(sx, sy) if cache is None or (key, t) not in cache]
                if not turns or not inside(sx, sy):
                    continue  # judged from the cache (a re-rank), or not a spot at all
                q0 = quat_at((sx, sy))
                ask += [((sx, sy), yaw_about_world_z(q0, t), (key, t)) for t in turns]
            if ask:
                got = clearance_batch(tmap, [a[0] for a in ask], [a[1] for a in ask], lid_r, tips_h)
                rooms = {a[2]: g for a, g in zip(ask, got, strict=True)}
        for sx, sy, _key in todo:
            judge(sx, sy, rooms)

    def judge(sx, sy, rooms=None):
        key = (round(sx, 4), round(sy, 4))
        if key in judged:
            return judged[key]
        if not inside(sx, sy):
            judged[key] = None
            return None
        q0 = quat_at((sx, sy))
        turned = []
        for t in turns_at(sx, sy):
            q = yaw_about_world_z(q0, t)
            if cache is not None and (key, t) in cache:
                room, what = cache[key, t]
            else:
                got = None if rooms is None else rooms.get((key, t))
                room, what = got if got is not None else clearance(tmap, (sx, sy), q, lid_r, tips_h)
                if cache is not None:
                    cache[key, t] = room, what
            turned.append(
                Spot(
                    xy=(float(sx), float(sy)),
                    turn=t,
                    room_m=room,
                    what=what or "nothing",
                    rotation=ang_diff(hand_yaw(q), held),
                )
            )
        clear = [s for s in turned if s.room_m >= 0.0]
        if not clear:
            judged[key] = max(turned, key=lambda s: s.room_m)
            return judged[key]
        if cache is not None and (key, "carry") in cache:
            carry, c_what = cache[key, "carry"]
        else:
            way = carry_clearance_fast if batched else carry_clearance
            carry, c_what, _at = way(tmap, (bx, by), (sx, sy), lid_r, carry_tips_h, lid_h, camera=carry_camera)
            if cache is not None:
                cache[key, "carry"] = carry, c_what
        clear = [replace(s, room_m=carry, what="%s on the carry" % c_what) if carry < s.room_m else s for s in clear]
        judged[key] = min(clear, key=lambda s: (*_rank(s), -s.room_m))
        return judged[key]

    grid = [(sx, sy) for sx in np.arange(x0, x1 + 1e-9, step) for sy in np.arange(y0, y1 + 1e-9, step)]
    judge_many(grid)
    coarse = [judged[(round(sx, 4), round(sy, 4))] for sx, sy in grid]
    half = 0.5 * step
    near = []
    for s in [s for s in coarse if s is not None and s.room_m >= -step]:
        for ox in (-half, 0.0, half):
            for oy in (-half, 0.0, half):
                near.append((s.xy[0] + ox, s.xy[1] + oy))
    judge_many(near)
    every = [s for s in judged.values() if s is not None]
    if judged_out is not None:
        judged_out.extend(every)
    found = [s for s in every if s.room_m >= 0.0]
    nearest = max(every, key=lambda s: s.room_m, default=None)
    found.sort(key=lambda s: (*_rank(s), math.hypot(s.xy[0] - bx, s.xy[1] - by)))
    picked = []
    for s in found:
        if all(math.hypot(s.xy[0] - p.xy[0], s.xy[1] - p.xy[1]) >= SPOT_APART_M for p in picked):
            picked.append(s)
        if len(picked) == MAX_SPOTS:
            break
    why = None
    if not picked:
        why = (
            "nowhere in x %.2f to %.2f, y %.2f to %.2f has room for the lid and the hand among what the cameras "
            "see" % (x0, x1, y0, y1)
        )
        if nearest is not None:
            why += " (the roomiest, [%.2f, %.2f]: %s %.0f mm short of the room it needs)" % (
                nearest.xy[0],
                nearest.xy[1],
                nearest.what,
                -1000 * nearest.room_m,
            )
    return picked, why


# ---- the microwave's top: where the lid goes when the counter has no spot ----------------------------

# THE MICROWAVE'S TOP (owner 2026-12-04: "if it fails to find a spot for the lid, we need to just make it set
# the lid on top of the microwave. the microwave will ALWAYS be to the right of the box and will always be open.
# the scene camera will always see it too"). Found each run, never placed by hand: from the scene segmenter's
# microwave (its mask, else its box: scene_source.MicrowaveSeen, the outline of it each image column holds) and
# the counter the scene camera's depth measured (its height). Not from the depth ON the microwave: its glossy
# white face and dark window gave the 2026-12-04 frames no face at all — the window's points ran metres past
# it along the camera's rays, and points at the counter's height lay all over the face.
#  - its FRONT: where each column's lowest outline pixel's ray meets the counter (the microwave stands on it):
#    the line through those points (fit in xy), facing the camera;
#  - its TOP's height: where each column's highest outline pixel's ray meets the vertical plane over that line,
#    the median over the columns — where the camera stands under the top (it sees the front's top edge: the
#    demo kitchen's camera, 0.21 m over the counter, under a top ~0.27 m over it). A camera over the top sees
#    the top itself: then its height is the highest of the depth's points under the outline (TOP_HEIGHT_PCT of
#    them), and how far back it runs is where those level ones lie;
#  - its width: where along the front the columns' points lie (TOP_SPAN_PCT; the frame may cut it);
#  - from below, nothing of how far back the top runs is seen, and it is taken to run back as far as one lid
#    needs (top_depth_needed): the lid's spot is the nearest place on it, and whatever the counter map saw
#    standing taller there (the wall behind) still refuses it (top_map). A box with no mask outlines the
#    microwave by its box's rows: its front and top as the box's bottom and top rows see them, the top a
#    little high where the box's top row is the near corner's (said: MicrowaveTop.masked).
# The spot (top_spots): on the top, the lid's rim TOP_FRONT_CLEAR_M behind the front (the open door hangs off
# it; the front's fit errs a cell) and TOP_SIDE_CLEAR_M inside its sides and its back, nearest the arm first.
TOP_MIN_COLUMNS = 8  # image columns of the outline whose rays meet the counter in front of the camera
TOP_SPAN_PCT = (5.0, 95.0)
TOP_STANDS_M = 0.03  # a top this far over the counter at least, or it is not one
TOP_HEIGHT_PCT = 90.0
TOP_LEVEL_M = 0.02  # a depth point this near the top's height, behind the front, is the top seen from above
TOP_ABOVE_M = 0.04  # what the map has standing this far over the top stands on it (the face's speckle is less)
TOP_FRONT_CLEAR_M = 0.04
TOP_SIDE_CLEAR_M = 0.03


@dataclass(frozen=True)
class MicrowaveTop:
    """The microwave's top (microwave_top): its height `z` in the base frame and `rise` over the counter, its
    front edge from `front` (x, y) along `along` (a unit vector in xy) for `span` (s0, s1), and back from it along
    `back` (unit, away from the camera) for `depth`; `depth_seen` False where the camera, below the top, saw none
    of it and `depth` is the least one lid needs (top_depth_needed); `columns` the image columns it was found
    from, `masked` whether those were the segmenter's mask (else its box)."""

    z: float
    rise: float
    front: tuple
    along: tuple
    back: tuple
    span: tuple
    depth: float
    depth_seen: bool
    columns: int
    masked: bool = True

    def local(self, x, y):
        """(along the front, back from it) of base-frame (x, y), arrays alike."""
        dx, dy = np.asarray(x, float) - self.front[0], np.asarray(y, float) - self.front[1]
        return dx * self.along[0] + dy * self.along[1], dx * self.back[0] + dy * self.back[1]

    def at(self, s, t):
        """The base-frame (x, y) `s` along the front and `t` back from it."""
        return (
            float(self.front[0] + s * self.along[0] + t * self.back[0]),
            float(self.front[1] + s * self.along[1] + t * self.back[1]),
        )

    def inside(self, x, y, inset=0.0):
        s, t = self.local(x, y)
        return (s >= self.span[0] + inset) & (s <= self.span[1] - inset) & (t >= inset) & (t <= self.depth - inset)

    def centre(self):
        return self.at(0.5 * (self.span[0] + self.span[1]), 0.5 * self.depth)

    def says(self):
        a, b = self.at(self.span[0], 0.0), self.at(self.span[1], 0.0)
        return "its top %.3f (%.0f mm over the counter), its front from [%.2f, %.2f] to [%.2f, %.2f], %s %.0f mm%s" % (
            self.z,
            1000 * self.rise,
            a[0],
            a[1],
            b[0],
            b[1],
            "seen back" if self.depth_seen else "unseen from below: taken back",  # (top_depth_needed)
            1000 * self.depth,
            "" if self.masked else " (outlined by its box: no mask came)",
        )


def top_depth_needed(lid_r):
    """How far back from its front a top must run for the lid's spot nearest the front (top_spots' insets)."""
    return 2.0 * float(lid_r) + TOP_FRONT_CLEAR_M + TOP_SIDE_CLEAR_M


def _ray(k, R, u, v):
    """The base-frame direction of colour pixel (u, v) (arrays alike: (n, 3))."""
    k = np.asarray(k, float)
    d = np.stack([(np.asarray(u, float) - k[0, 2]) / k[0, 0], (np.asarray(v, float) - k[1, 2]) / k[1, 1]], -1)
    d = np.concatenate([d, np.ones((len(d), 1))], -1)
    return d @ np.asarray(R, float).T


def microwave_top(outline, k, T_base_color, table_z, lid_r, points=None, masked=True, why=None):
    """The MicrowaveTop the scene camera at `T_base_color` (4x4, its colour frame in the base frame; `k` its
    intrinsics) shows: `outline` (n, 3), each image column the microwave's detection covers as (u, its highest
    pixel's v, its lowest's), on the counter at `table_z`; `points` (m, 3) the depth's points under it (base
    frame), asked only of a camera over the top; `masked` False: the outline is its box's. None, said in `why`
    (a list), where too few columns meet the counter, or its top stands no higher than TOP_STANDS_M."""
    T = np.asarray(T_base_color, float)
    R, cam = T[:3, :3], T[:3, 3]
    cols = np.asarray(outline, float).reshape(-1, 3)
    low, high = _ray(k, R, cols[:, 0], cols[:, 2]), _ray(k, R, cols[:, 0], cols[:, 1])
    down = low[:, 2] < -1e-6
    s = np.where(down, (float(table_z) - cam[2]) / np.where(down, low[:, 2], -1.0), np.nan)
    feet = cam[:2] + s[:, None] * low[:, :2]
    ok = down & np.isfinite(feet).all(axis=1)
    if ok.sum() < TOP_MIN_COLUMNS:
        if why is not None:
            why.append("%d of its %d image columns meet the counter in front of the camera" % (ok.sum(), len(cols)))
        return None
    feet, high = feet[ok], high[ok]
    p0 = feet.mean(axis=0)
    _w, vec = np.linalg.eigh(np.cov((feet - p0).T))
    along = vec[:, 1]
    n = np.array([-along[1], along[0]])
    if n @ (cam[:2] - p0) < 0.0:
        n = -n  # toward the camera: the front
    # each column's top: its highest pixel's ray where it meets the plane over the front line
    reach = ((feet - cam[:2]) @ n) / np.where(np.abs(high[:, :2] @ n) > 1e-9, high[:, :2] @ n, np.nan)
    z = float(np.nanmedian(cam[2] + reach * high[:, 2]))
    depth, seen = None, False
    if points is not None and len(points) and float(cam[2]) > z:
        pts = np.asarray(points, float).reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts):
            z = float(np.percentile(pts[:, 2], TOP_HEIGHT_PCT))
            behind = -((pts[:, :2] - p0) @ n)
            level = behind[(np.abs(pts[:, 2] - z) < TOP_LEVEL_M) & (behind > 0.0)]
            if len(level) >= MIN_THING_CELLS:
                depth, seen = float(np.percentile(level, 95.0)), True
    if not math.isfinite(z) or z - float(table_z) < TOP_STANDS_M:
        if why is not None:
            why.append("its top reads %.0f mm over the counter" % (1000 * (z - float(table_z))))
        return None
    span = tuple(float(v) for v in np.percentile((feet - p0) @ along, TOP_SPAN_PCT))
    return MicrowaveTop(
        z=z,
        rise=z - float(table_z),
        front=(float(p0[0]), float(p0[1])),
        along=(float(along[0]), float(along[1])),
        back=(float(-n[0]), float(-n[1])),
        span=span,
        depth=top_depth_needed(lid_r) if depth is None else depth,
        depth_seen=seen,
        columns=int(ok.sum()),
        masked=bool(masked),
    )


def top_map(tmap, top):
    """`tmap` (the counter's map) as a TableMap of the microwave's `top`: heights over the top, every cell
    known — on the top (a cell whose square may reach it: top_spots' margins hold a cell), nothing stands but
    what the counter map has TOP_ABOVE_M taller than it; off the top, a drop (`off`), but for what stands taller
    than the top there (the wall behind it). What off_table,
    clearance and the hand's set-down are asked of a spot on the top, as of one on the counter."""
    X, Y = tmap.centres()
    over = tmap.tall - float(top.rise)
    above = np.isfinite(over) & (over > TOP_ABOVE_M)
    on = top.inside(X, Y, inset=-0.5 * math.sqrt(2.0) * tmap.cell)  # a cell any of whose square may be on it
    return replace(
        tmap,
        tall=np.where(above, over, np.nan),
        seen=np.ones_like(tmap.seen),
        off=~on & ~above,
    )


def with_footprint(tmap, top):
    """`tmap` (the counter's) with the microwave standing where its `top` says: from its front back to the map's
    end, across its span, `top.rise` tall (or what the map has taller). The scene camera sees no depth on its
    glossy face, and nothing behind it: with unseen cells no longer refusing a spot (UNSEEN_REFUSES), the
    microwave would be free counter to the spot search (2026-12-04 run 212019's frame replayed: a "clear" spot
    at [0.51, -0.52] over the microwave's front corner, every cell under it unseen). What it hides behind it is
    no counter a lid may be let go on."""
    if tmap is None:
        return None
    X, Y = tmap.centres()
    s, t = top.local(X, Y)
    half = 0.5 * math.sqrt(2.0) * tmap.cell
    on = (s >= top.span[0] - half) & (s <= top.span[1] + half) & (t >= -half)
    tall = np.where(on, np.fmax(tmap.tall, float(top.rise)), tmap.tall)
    return replace(tmap, tall=tall, seen=tmap.seen | on, off=tmap.off & ~on)


def top_spots(top, lid_r, near_xy, step=SPOT_STEP_M):
    """[(x, y)]: the lid's spots on the microwave's `top`, `step` apart, the lid's rim TOP_FRONT_CLEAR_M behind
    its front and TOP_SIDE_CLEAR_M inside its sides and back, the nearest `near_xy` (where the hand holds the
    lid) first. [] where the top is too small for the lid."""
    r = float(lid_r)
    s0, s1 = top.span[0] + r + TOP_SIDE_CLEAR_M, top.span[1] - r - TOP_SIDE_CLEAR_M
    t0, t1 = r + TOP_FRONT_CLEAR_M, top.depth - r - TOP_SIDE_CLEAR_M
    if s1 < s0 - 1e-9 or t1 < t0 - 1e-9:
        return []
    out = [top.at(s, t) for s in np.arange(s0, s1 + 1e-9, step) for t in np.arange(t0, t1 + 1e-9, step)]
    out.sort(key=lambda p: math.hypot(p[0] - float(near_xy[0]), p[1] - float(near_xy[1])))
    return out


# WRIST_NEAREST_M (constants; read here and by wrist_finder under this module's name): nearer the wrist lens
# than that is the hand itself. Worked out there from how far out of the flange the fingertips end.


def depth_points(depth, k, rot_cam, trans_cam, stride=2):
    """A depth frame (metres, aligned to `k`) as points in the base frame,
    the camera at (rot_cam, trans_cam) there — the wrist's frame at staging,
    looking straight down at the table around the box (its lid ~22 cm off),
    without the fingers it can see in front of it."""
    d = np.asarray(depth, np.float32)[::stride, ::stride]
    v, u = np.nonzero(np.isfinite(d) & (d > WRIST_NEAREST_M) & (d < 2.0))
    z = d[v, u].astype(float)
    kk = np.asarray(k, float)
    x = (u * stride - kk[0, 2]) / kk[0, 0] * z
    y = (v * stride - kk[1, 2]) / kk[1, 1] * z
    return np.stack([x, y, z], -1) @ np.asarray(rot_cam, float).T + np.asarray(trans_cam, float)


# What stands on the table, for the PLANNER. The spot search above checks
# the hand at the set-down and the carry's straight line; the planner plans
# every motion of the whole arm, and knew nothing the cameras saw (17:57:
# the microwave was in no world it was given). Here the map's standing
# squares become cuboids for its collision world (worlds.WorldStore.seen):
# each square's column from the table up to the tallest point standing in
# it. Nothing is surveyed or named: whatever the cameras see standing this
# run, and only that, is in it.
# rammp-curobo holds 60 cuboids a world (collision_cache_obb); the floor
# keep-out, the table, the box and the placed lid take 4 of them
PLANNER_BOXES = 40
BOX_CLEAR_M = 0.03  # what stands this close to the box's cuboid is the box: its holder, its edges' flying pixels
ARM_CLEAR_M = 0.10  # ... and this close to the arm's centre line when the world is made, the arm (or touching it)
KEEP_CLEAR_M = 0.10  # no merged cuboid covers free table this close to a lid spot: HAND_PARTS reach 0.099 m out
MERGE_GAP = 10  # squares: only cuboids this close are merged while any such pair may be


def _grow(mask, i, j, order):
    """The rectangle of `mask` squares grown from (i, j), a side at a time
    in `order` (0: +y, 1: -y, 2: +x, 3: -x), as (i0, i1, j0, j1)."""
    nx, ny = mask.shape
    i0, i1, j0, j1 = i, i, j, j
    grew = True
    while grew:
        grew = False
        for side in order:
            if side == 0 and j1 + 1 < ny and mask[i0 : i1 + 1, j1 + 1].all():
                j1, grew = j1 + 1, True
            elif side == 1 and j0 > 0 and mask[i0 : i1 + 1, j0 - 1].all():
                j0, grew = j0 - 1, True
            elif side == 2 and i1 + 1 < nx and mask[i1 + 1, j0 : j1 + 1].all():
                i1, grew = i1 + 1, True
            elif side == 3 and i0 > 0 and mask[i0 - 1, j0 : j1 + 1].all():
                i0, grew = i0 - 1, True
    return i0, i1, j0, j1


def _cover(mask):
    """Rectangles of `mask` squares that cover all of them: each time, of
    the rectangles grown from every square (along y first, and along x
    first), the one covering the most squares not covered yet."""
    cands = np.array(
        sorted(
            {
                _grow(mask, i, j, o)
                for i, j in zip(*np.nonzero(mask), strict=False)
                for o in ((0, 1, 2, 3), (2, 3, 0, 1))
            }
        ),
        int,
    ).reshape(-1, 4)
    a, b, c, d = cands.T
    todo = mask.copy()
    out = []
    while todo.any():
        P = np.pad(todo.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        gain = P[b + 1, d + 1] - P[a, d + 1] - P[b + 1, c] + P[a, c]
        k = int(np.argmax(gain))
        todo[a[k] : b[k] + 1, c[k] : d[k] + 1] = False
        out.append(tuple(int(v) for v in cands[k]))
    return out


def _merge(rects, blocked, forbid, budget):
    """Merge rectangles [i0, i1, j0, j1, height] pairwise until at most
    `budget` remain: each time the pair whose enclosing rectangle, at the
    taller one's height, blocks the least volume not blocked yet. No merge
    may raise `blocked` (the height blocked per square, 0 where free) where
    `forbid` is set. Returns the rectangles (over budget when nothing may
    merge). A pair's cost changes only where a merge blocked more, so only
    the pairs over it are judged again."""
    live = {k: list(r) for k, r in enumerate(rects)}
    nxt = len(live)

    def judge(rp, rq, gap):
        if max(max(rp[0], rq[0]) - min(rp[1], rq[1]), max(rp[2], rq[2]) - min(rp[3], rq[3])) > gap:
            return None
        a, b, c, d = min(rp[0], rq[0]), max(rp[1], rq[1]), min(rp[2], rq[2]), max(rp[3], rq[3])
        h = max(rp[4], rq[4])
        up = h - blocked[a : b + 1, c : d + 1]
        if (forbid[a : b + 1, c : d + 1] & (up > 1e-9)).any():
            return None
        return float(np.clip(up, 0.0, None).sum()), [a, b, c, d, h]

    for gap in (MERGE_GAP, max(blocked.shape)):
        keys = sorted(live)
        pairs = {}
        for x, p in enumerate(keys):
            for q in keys[x + 1 :]:
                got = judge(live[p], live[q], gap)
                if got is not None:
                    pairs[(p, q)] = got
        while len(live) > budget and pairs:
            (p, q), (_cost, r) = min(pairs.items(), key=lambda kv: (kv[1][0], kv[0]))
            del live[p], live[q]
            a, b, c, d, h = r
            blocked[a : b + 1, c : d + 1] = np.maximum(blocked[a : b + 1, c : d + 1], h)
            pairs = {k: v for k, v in pairs.items() if p not in k and q not in k}
            for k, (_c, u) in list(pairs.items()):  # their volume changed only where this one blocks
                if u[0] <= b and a <= u[1] and u[2] <= d and c <= u[3]:
                    got = judge(live[k[0]], live[k[1]], gap)
                    if got is None:
                        del pairs[k]
                    else:
                        pairs[k] = got
            for s_ in live:
                got = judge(live[s_], r, gap)
                if got is not None:
                    pairs[(s_, nxt)] = got
            live[nxt] = r
            nxt += 1
        if len(live) <= budget:
            break
    return [live[k] for k in sorted(live)]


def obstacle_boxes(tmap, table_z, box_xy, box_half, arm_points=None, keep_clear=(), budget=PLANNER_BOXES):
    """(cuboids, note): what `tmap` knows stands on the table, as at most
    `budget` cuboid dicts (name, position, dims) for the planner's world,
    standing on the table at `table_z` (heights are the map's, above the
    plane the points showed), and what was made of them.

    Left out: what stands within BOX_CLEAR_M of the box's cuboid (centred
    on `box_xy`, `box_half` its half-width: the world's container cuboid is
    the box), and what reaches within ARM_CLEAR_M of `arm_points` (the
    arm's centre line, kinematics.ArmChain.points: the arm itself, which
    would put every start in collision). The squares are covered by
    rectangles, merged where that blocks the least table not standing
    (conservative: a merged cuboid is the taller one's height), never over
    the box, the arm, or free table within KEEP_CLEAR_M of a `keep_clear`
    (x, y): the lid spots. When even then there are too many, the smallest
    are left out, and the note says so."""
    c = tmap.cell
    X, Y = tmap.centres()
    tz = float(table_z)
    stands = np.isfinite(tmap.tall)
    H = np.where(stands, tmap.tall, 0.0)
    near_box = (np.abs(X - float(box_xy[0])) - 0.5 * c < float(box_half) + BOX_CLEAR_M) & (
        np.abs(Y - float(box_xy[1])) - 0.5 * c < float(box_half) + BOX_CLEAR_M
    )
    forbid = near_box.copy()
    under_arm = np.zeros_like(stands)
    if arm_points is not None and len(arm_points) > 1:
        pts = np.asarray(arm_points, float)
        for a, b in zip(pts[:-1], pts[1:], strict=False):
            for t in np.linspace(0.0, 1.0, max(2, int(np.ceil(np.linalg.norm(b - a) / c)) + 1)):
                s = a + t * (b - a)
                near = np.hypot(_to_square(X - s[0], 0.5 * c), _to_square(Y - s[1], 0.5 * c)) <= ARM_CLEAR_M
                forbid |= near
                under_arm |= near & stands & (H >= s[2] - tz - ARM_CLEAR_M)
    for x, y in keep_clear:
        forbid |= ~stands & (np.hypot(_to_square(X - x, 0.5 * c), _to_square(Y - y, 0.5 * c)) <= KEEP_CLEAR_M)
    mask = stands & ~near_box & ~under_arm
    mask &= ~_small_things(mask, MIN_THING_CELLS)  # what is left of the box's or the arm's surroundings is not a thing
    rects = [
        [a, b, cc, d, float(H[a : b + 1, cc : d + 1][mask[a : b + 1, cc : d + 1]].max())]
        for a, b, cc, d in _cover(mask)
    ]
    blocked = np.where(mask, H, 0.0)
    rects = _merge(rects, blocked, forbid, budget)
    left_out = 0
    if len(rects) > budget:
        rects.sort(key=lambda r: -(r[1] - r[0] + 1) * (r[3] - r[2] + 1) * r[4])
        left_out, rects = len(rects) - budget, rects[:budget]
    boxes = []
    for k, (a, b, cc, d, h) in enumerate(sorted(rects)):
        boxes.append(
            {
                "name": "%s%02d" % (SEEN_PREFIX, k),
                "position": [
                    float(tmap.x0 + 0.5 * (a + b + 1) * c),
                    float(tmap.y0 + 0.5 * (cc + d + 1) * c),
                    tz + 0.5 * h,
                ],
                "dims": [float((b - a + 1) * c), float((d - cc + 1) * c), float(h)],
            }
        )
    covered = np.zeros_like(stands)
    for a, b, cc, d, _h in rects:
        covered[a : b + 1, cc : d + 1] = True
    note = dict(
        boxes=len(boxes),
        squares=int(mask.sum()),
        free_blocked=int((covered & ~mask).sum()),
        under_arm=int(under_arm.sum()),
        left_out=left_out,
        tallest_m=round(max((r[4] for r in rects), default=0.0), 3),
    )
    return boxes, note


# The counter's EDGES, for box_opening's own body check (runtime/body Body.with_obstacles, through
# runtime/approach.set_obstacles): the planner plans in no world at all (worlds.py), and box_opening's
# plan-free lines were held out of the chair and its user only. Nothing knew about the cabinet: the
# chair study (2026-11-06, side counter 0.91 m, gap 0.02, box at (0.50, 0.236)) drove the upper arm
# 10.8 mm into the counter's edge on the way in, 583 N. A kitchen cabinet the seated user cannot go
# under is solid from its counter top to the floor, so where the map sees its top meet what lies past
# it (TableMap.off: points well below the top plane, the floor or the cabinet's face), that edge and
# the solid behind it are keep-out. Only an edge the cameras saw this run, only as far along it as
# they saw it: where the map shows none, nothing is kept out (and the run says so).
EDGE_MIN_CELLS = 5  # an edge is a run of at least this many boundary cells (10 cm): speckle is not one
EDGE_LINE_TOL_M = 0.75 * CELL_M  # ... each within this of its line (a cell's boundaries meet on one)
EDGE_GAP_CELLS = 2  # ... and no gap along it wider than this many cells (a broken run is two)
EDGE_ANGLES = 180  # directions tried for an edge's line, over half a turn (1 deg apart)
# ... on at most this many lines: a counter's corner shows two, a sink in it four more (a cap of 3
# let a sink's rims, longer than the part of a side edge seen, crowd that edge out)
MAX_EDGES = 6
# An edge has the counter behind it and none past it. Flatbot's bench maps (2026-11-03 15:53,
# 15:54, 16:32) hold lines of past-the-edge cells INSIDE the table, the table going on 2-4 cm past
# them (a gap between its boards, or the floor through it): a groove, not an edge, either side of it.
# So the counter must be seen at least EDGE_MIN_DEPTH_M behind the line, and no more than
# EDGE_BEYOND_FRAC of the cells EDGE_BEYOND_M past it may be counter.
EDGE_MIN_DEPTH_M = 3 * CELL_M
# Past the edge a camera over the counter sees nothing at first (the counter hides the floor below
# its edge), then the floor or the user's lap: the wrist at the chair study's side look (11-06, eye
# 0.36 m over the 0.91 m counter) saw the floor 8-13 cells past the counter's last. What lies past at
# most this far beyond unseen cells is past the edge too; nothing seen past it is no edge (the view's
# own end, or the far side of a thing that stands).
EDGE_SHADOW_M = 0.30
EDGE_BEYOND_M = 3 * CELL_M
EDGE_BEYOND_FRAC = 0.25
# The keep-out, per edge, in the map's frame (the base frame: arm_mount on flatbot):
#  - "the edge": where the edge may be — from half a cell inside the boundary (the last counter
#    cell's outer side) to a whole cell past it: a camera that sees the cabinet's face puts its points
#    in the first cell past the edge, so that cell can read past-the-edge with most of it counter (the
#    chair study's side scenes: the boundary 4-19 mm inside the face) — from the counter's top down
#    COUNTER_SOLID_M, padded as the planner pads a world (Body.with_obstacles: 0.02 per side), so the
#    arm keeps the planner's margin off the face, and above the top along the edge;
#  - "the counter": the solid behind it, as deep as the map saw the counter there, its padded top
#    COUNTER_TOP_CLEAR_M from the counter's top: no part of the arm goes down into the counter. The
#    hand comes down onto it, though: the robot file's 2F-85 spheres (locked open, 32 mm past the
#    real 131 mm tips) stand ~1 mm over the table, buffered, with the tips 33 mm up, and flatbot's
#    2026-11-03 16:32 set-down flight went 1 mm into a top padded to 5 mm over it. The set-down's
#    touch now ends reach_lid_off.SETDOWN_PAST_M (8 mm) UNDER where the plan has the lid meet the
#    table, the tips 15 mm up (2026-11-17: its watch lets go only where it feels the table, and a
#    reference that stops over the table never feels one): those spheres 17 mm under the table's top.
#    So the padded top stands 25 mm UNDER the counter's top (it was 5); the set-down's own watch
#    feels the table and stops there.
COUNTER_SOLID_M = 1.2  # to the floor: a counter stands at most ~1 m tall, and nothing reaches under the floor
COUNTER_TOP_CLEAR_M = -0.025
# ... for the hand as flatbot's robot file had it when that was sized: its spheres, buffered, 37 mm past the
# point the heights go by (0.168 m out of the flange). A description with the sensor puck has the gripper, and
# the planner's spheres on it, 14 mm further out, the flange where it flew: at the set-down's touch end they
# reach 36 mm under the plan's table, 11 mm into this top (2026-11-19). So the top goes down by what the run's
# own robot file reaches further than it was sized for (Body.robot_hand_reach_m), and by nothing where it
# reaches no further: -25 mm, to the last bit, on the description the runs were flown on.
COUNTER_TOP_SIZED_REACH_M = 0.037


def counter_top_clear_m():
    """COUNTER_TOP_CLEAR_M for the hand as the run's body model has it (runtime/approach.body_check): lower
    by how much further past the point the heights go by its robot file's hand spheres reach than
    COUNTER_TOP_SIZED_REACH_M; COUNTER_TOP_CLEAR_M itself with no body model, or a hand that reaches no
    further."""
    from box_opening.constants import HEIGHTS_POINT_FROM_FLANGE_M
    from box_opening.runtime import approach

    reach = getattr(approach.body_check(), "robot_hand_reach_m", None)
    if reach is None:
        return COUNTER_TOP_CLEAR_M
    further = round(float(reach) - HEIGHTS_POINT_FROM_FLANGE_M - COUNTER_TOP_SIZED_REACH_M, 6)
    return COUNTER_TOP_CLEAR_M - max(further, 0.0)


COUNTER_MAX_DEPTH_M = 0.8  # the solid behind an edge reaches back at most this far (the map's own reach)


@dataclass(frozen=True)
class Edge:
    """A counter edge the map saw (counter_edges), in the map's frame (xy)."""

    point: tuple  # the middle of the part seen, on the edge's line
    along: tuple  # unit vector along the edge
    out: tuple  # unit vector away from the counter: toward what lies past its edge
    length_m: float  # how much of the edge the map saw, end to end (whole cells)
    depth_m: float  # how far behind the edge the map saw the counter, along the part seen
    cells: int  # the boundary cells it was fitted to

    def summary(self):
        return {
            "point": [round(float(v), 3) for v in self.point],
            "out": [round(float(v), 3) for v in self.out],
            "length_m": round(float(self.length_m), 3),
            "depth_m": round(float(self.depth_m), 3),
            "cells": int(self.cells),
        }


def _shifted(a, di, dj):
    """`a` moved so out[i, j] = a[i + di, j + dj] (False past its edge)."""
    out = np.zeros_like(a)
    nx, ny = a.shape
    if abs(di) >= nx or abs(dj) >= ny:
        return out
    out[max(0, -di) : nx - max(0, di), max(0, -dj) : ny - max(0, dj)] = a[
        max(0, di) : nx - max(0, -di), max(0, dj) : ny - max(0, -dj)
    ]
    return out


def _boundary(tmap, shadow_cells=None):
    """(midpoints (m, 2), outward steps (m, 2)): where, along a row or a column, a cell of counter
    (seen and not past the edge: the table and what stands on it) is followed by cells past its edge
    (TableMap.off) — next to it, or past at most `shadow_cells` (EDGE_SHADOW_M) the camera could not
    see: a camera over the counter sees its top up to the edge, then the floor (or what stands lower
    beyond it, the user's lap) only past the counter's shadow. Each as the counter cell's outer side
    and the unit step out of it."""
    shadow = int(round(EDGE_SHADOW_M / tmap.cell)) if shadow_cells is None else int(shadow_cells)
    counter = tmap.seen & ~tmap.off
    off, unseen = tmap.off, ~tmap.seen
    X, Y = tmap.centres()
    mids, outs = [], []
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        going = counter.copy()  # counter cells whose every cell past them so far is unseen
        found = np.zeros_like(counter)
        for k in range(1, shadow + 2):
            found |= going & _shifted(off, k * di, k * dj)
            going &= _shifted(unseen, k * di, k * dj)
            if not going.any():
                break
        i, j = np.nonzero(found)
        mids.append(np.stack([X[i, j] + 0.5 * di * tmap.cell, Y[i, j] + 0.5 * dj * tmap.cell], -1))
        outs.append(np.tile([float(di), float(dj)], (len(i), 1)))
    return np.concatenate(mids), np.concatenate(outs)


def _runs(s, gap_m):
    """The runs of the values `s` with no gap wider than `gap_m` between neighbours, each as indices
    into `s` in order along it."""
    order = np.argsort(s)
    return np.split(order, np.flatnonzero(np.diff(s[order]) > gap_m) + 1)


def _densest_band(P, normals):
    """Of every direction `normals` (A, 2), the band of offsets along it two EDGE_LINE_TOL_M bins
    wide holding the most of points `P` (m, 2): (how many, the direction's index, its first bin, each
    point's bin along every direction (m, A)). Every bin is counted, the last on its own too; ties go
    to the first direction, then the lowest band."""
    q = np.floor((P @ normals.T) / EDGE_LINE_TOL_M).astype(np.int64)
    q0 = q.min(axis=0)
    width = int((q - q0).max()) + 2  # an empty bin past the last: the band (last, last + 1) is counted
    A = len(normals)
    counts = np.bincount((q - q0 + np.arange(A) * width).ravel(), minlength=A * width).reshape(A, width)
    pair = counts[:, :-1] + counts[:, 1:]
    a, k = np.unravel_index(int(np.argmax(pair)), pair.shape)
    return int(pair[a, k]), int(a), int(q0[a] + k), q


def _edge(mids, run, t, n, counter, X, Y, cell):
    """The Edge of boundary points `mids[run]` on the line along `t` (`n` out of the counter), or None
    where it is a groove in the counter or a sliver of it: the counter seen less than
    EDGE_MIN_DEPTH_M behind it, or more than EDGE_BEYOND_FRAC of the cells EDGE_BEYOND_M past it
    counter."""
    c = mids[run].mean(axis=0)
    s = (mids[run] - c) @ t
    s0, s1 = float(s.min()) - 0.5 * cell, float(s.max()) + 0.5 * cell
    mid = c + 0.5 * (s0 + s1) * t
    # how far back the counter was seen along the part seen, and how much of it lies past
    rel = np.stack([X.ravel() - mid[0], Y.ravel() - mid[1]], -1)
    span = np.abs(rel @ t) <= 0.5 * (s1 - s0)
    back = -(rel @ n)
    behind = span & counter.ravel() & (back > 0.0)
    depth = float(back[behind].max()) + 0.5 * cell if behind.any() else 0.0
    past = span & (back < 0.0) & (back >= -EDGE_BEYOND_M)
    if depth < EDGE_MIN_DEPTH_M or counter.ravel()[past].sum() > EDGE_BEYOND_FRAC * max(1, past.sum()):
        return None
    return Edge(
        point=(float(mid[0]), float(mid[1])),
        along=(float(t[0]), float(t[1])),
        out=(float(n[0]), float(n[1])),
        length_m=s1 - s0,
        depth_m=min(depth, COUNTER_MAX_DEPTH_M),
        cells=len(run),
    )


def counter_edges(tmap, min_cells=EDGE_MIN_CELLS, max_edges=MAX_EDGES):
    """The counter's edges `tmap` shows, longest first: straight runs of at least `min_cells`
    boundary cells where its counter ends and what lies past its edge begins, next to it or past its
    shadow (_boundary), on at most `max_edges` lines, each fitted to its own (every direction
    EDGE_ANGLES apart, the band EDGE_LINE_TOL_M either side holding the most boundary points
    (_densest_band), refined by least squares). Every run along a line with no gap wider than
    EDGE_GAP_CELLS is an edge of its own (where something hid the floor past part of it, the part
    either side), with the counter seen EDGE_MIN_DEPTH_M behind it and none past it (EDGE_BEYOND_M,
    EDGE_BEYOND_FRAC). Each only as long as the part the cameras saw. [] when it shows none: a map
    that saw no edge keeps nothing out."""
    if tmap is None:
        return []
    mids, outs = _boundary(tmap)
    counter = tmap.seen & ~tmap.off
    X, Y = tmap.centres()
    left = np.ones(len(mids), bool)
    th = np.arange(EDGE_ANGLES) * math.pi / EDGE_ANGLES
    normals = np.stack([np.cos(th), np.sin(th)], -1)  # (A, 2): each direction's line normal
    edges, lines = [], 0
    while left.sum() >= min_cells and lines < max_edges:
        P, steps = mids[left], outs[left]
        most, a, k, q = _densest_band(P, normals)
        if most < min_cells:
            break
        n = normals[a]
        band = (q[:, a] == k) | (q[:, a] == k + 1)
        # the side the counter is on: what lies past the edge is where the steps lead
        sign = 1.0 if float((steps[band] @ n).sum()) >= 0.0 else -1.0
        on = band & ((steps @ n) * sign > 0.0)
        idx = np.flatnonzero(left)[on]
        if len(idx) < min_cells:
            left[np.flatnonzero(left)[band]] = False
            continue
        # least squares through them, then every unbroken run along it
        c = mids[idx].mean(axis=0)
        _u, _s, vt = np.linalg.svd(mids[idx] - c)
        t = vt[0] / np.linalg.norm(vt[0])
        n = np.array([-t[1], t[0]])
        n = n if float(n @ (sign * normals[a])) > 0.0 else -n
        left[idx] = False  # this line's points are spent, its runs' and the strays'
        found = [
            _edge(mids, idx[run], t, n, counter, X, Y, tmap.cell)
            for run in _runs((mids[idx] - c) @ t, (EDGE_GAP_CELLS + 1) * tmap.cell)
            if len(run) >= min_cells
        ]
        found = [e for e in found if e is not None]
        edges += found
        lines += bool(found)
    return sorted(edges, key=lambda e: -e.length_m)


def counter_keep_out(edges, table_z, cell=CELL_M, pad_m=PLANNER_PADDING_M):
    """The keep-out boxes of `edges` (counter_edges) for runtime/body Body.with_obstacles: per edge
    "cabinet/edge<k>" (where the edge may be, from the counter's top at `table_z` down
    COUNTER_SOLID_M) and "cabinet/counter<k>" (the solid behind it, its top lowered so that, padded
    `pad_m` as with_obstacles pads it, it stands COUNTER_TOP_CLEAR_M from the counter's top: 25 mm
    under it), each a dict (name, centre, half, rotation: columns along, out, up)."""
    boxes = []
    top = float(table_z)
    for k, e in enumerate(edges):
        t, n = np.array(e.along, float), np.array(e.out, float)
        if t[0] * n[1] - t[1] * n[0] < 0.0:  # a right-handed box frame: along x out = up
            t = -t
        R = np.array([[t[0], n[0], 0.0], [t[1], n[1], 0.0], [0.0, 0.0, 1.0]])
        p = np.array(e.point, float)
        half_t = 0.5 * float(e.length_m)
        bottom = top - COUNTER_SOLID_M
        f = p + n * (0.25 * float(cell))  # the middle of [-0.5, +1.0] cell about the boundary, outward
        boxes.append(
            {
                "name": "cabinet/edge%d" % k,
                "centre": [float(f[0]), float(f[1]), 0.5 * (top + bottom)],
                "half": [half_t, 0.75 * float(cell), 0.5 * (top - bottom)],
                "rotation": R.tolist(),
            }
        )
        depth = max(float(e.depth_m) - 0.5 * float(cell), 0.0)
        if depth <= 0.0:
            continue
        under_top = top + counter_top_clear_m() - float(pad_m)
        c = p - n * (0.5 * float(cell) + 0.5 * depth)
        boxes.append(
            {
                "name": "cabinet/counter%d" % k,
                "centre": [float(c[0]), float(c[1]), 0.5 * (under_top + bottom)],
                "half": [half_t, 0.5 * depth, 0.5 * (under_top - bottom)],
                "rotation": R.tolist(),
            }
        )
    return boxes
