"""Shelf view's items: SAM 3's masks on the wrist camera + its aligned depth -> items placed in 3D.

An item is a food container, a cup or a can (the prompts SAM 3 found it with). Its points (the
mask's pixels, eroded, at the depth frame of the mask's stamp, deprojected and put in arm.frame S)
are described in the held fridge front's axes (fridge_front.FrontTracker's front, held fixed for
the run):

    n   level, INTO the fridge          depth    along n from the front plane (+ = inside)
    a   level, to the robot's LEFT      lateral  along a from the front's centre (+ = left)
    up  world up                        height   along up from the front's centre

Only the item's face toward the camera is seen, so its depth extent is a guess: the larger of what
the points span along n and its width (cans, cups and most containers are about as deep as wide).

Items outside the fridge body -- in front of the front plane (the door's bins), or past its sides,
top or bottom -- are not items (in_fridge). Two detections closer than merge_m are one item (the
same thing found by two prompts, or from two scan views): the higher score is kept. A mask that
reaches the image's edge (cut_by_edge) may be only part of its item, placed off its centre by more
than merge_m (a lower shelf's cup seen over the shelf's front edge: only its top): one whose centre
lies in the box of an item seen whole is that item (part_of).

Pure (numpy only): the ROS side hands in arrays and plain tuples.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

MAX_POINTS = 4000  # mask points used per item (subsampled)
MIN_POINTS = 20
ROUND = ("can", "cup")  # classes as deep as wide (item_from_points)
FRONT_PCT = 10.0  # the item's face: this percentile of its points along n
EXTENT_PCT = (5.0, 95.0)  # its extents: between these percentiles
EDGE_PX = 2  # a mask's box within this of the image's edge: the item may run on past it
PART_MARGIN_M = 0.03  # a cut item's centre within this of a whole item's box: part of it


@dataclass(frozen=True)
class Item:
    item_id: str  # "<class>_<n>", unique in one run ("food_container_1")
    cls: str  # the prompt that found it
    score: float
    center: tuple  # (x, y, z) in S: the centre of its 3D box
    size: tuple  # (depth, width, height): its box's extents along (n, a, up), m
    depth: float  # its face toward the robot, along n from the front plane (+ = inside), m
    lateral: float  # its centre along a (+ = left as seen from the robot), m
    height: float  # its centre along up, m
    bottom: float  # its lowest point along up, m
    box: tuple  # (x0, y0, x1, y1) on the wrist image it was found in, px
    stamp_ns: int  # that image's stamp
    handle: bool = False  # a cup with a blue handle beside it: the drinking cup (handle_label.py)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("center", "size", "box"):
            d[k] = [round(float(v), 4) for v in d[k]]
        for k in ("score", "depth", "lateral", "height", "bottom"):
            d[k] = round(float(d[k]), 4)
        return d


# ------------------------------------------------------------------ the front's axes


def front_basis(front):
    """(origin, B) of a FrontTracker front: B's columns are (n, a, up), level, in S."""
    n = np.asarray(front["normal"], dtype=float)
    up = -np.asarray(front["R"], dtype=float)[:, 1]  # its y is world down
    up = up - float(up @ n) * n
    up /= np.linalg.norm(up)
    return np.asarray(front["origin"], dtype=float), np.column_stack([n, np.cross(up, n), up])


def to_front(front, pts_S) -> np.ndarray:
    """Points in S (N x 3, or one 3-vector) -> (depth, lateral, height) in the front's axes."""
    o, B = front_basis(front)
    return (np.asarray(pts_S, dtype=float) - o) @ B


def from_front(front, q) -> np.ndarray:
    """(depth, lateral, height) in the front's axes -> a point in S."""
    o, B = front_basis(front)
    return o + B @ np.asarray(q, dtype=float)


# ------------------------------------------------------------------ pixels -> points


def erode(mask: np.ndarray, r: int) -> np.ndarray:
    """Binary erosion by a (2r+1) square: drops the mask's edge pixels (mixed depth)."""
    if r <= 0:
        return mask
    h, w = mask.shape
    pad = np.zeros((h + 2 * r, w + 2 * r), dtype=bool)
    pad[r:-r, r:-r] = mask
    out = np.ones_like(mask, dtype=bool)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out &= pad[r + dy : r + dy + h, r + dx : r + dx + w]
    return out


def deproject(K, u, v, z) -> np.ndarray:
    """Pixels (u, v) at depth z (m) -> points in the optical frame (x right, y down, z forward);
    scalars give a 3-vector, arrays a 3 x N array."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return np.array([(u - cx) / fx * z, (v - cy) / fy * z, z])


def mask_points(depth_m, mask, K, z_range, max_points=MAX_POINTS) -> np.ndarray:
    """The mask's valid-depth pixels as camera-frame points (N x 3), subsampled to max_points."""
    rows, cols = np.nonzero(mask)
    z = depth_m[rows, cols]
    ok = np.isfinite(z) & (z >= z_range[0]) & (z <= z_range[1])
    rows, cols, z = rows[ok], cols[ok], z[ok]
    if rows.size > max_points:
        keep = np.linspace(0, rows.size - 1, max_points).astype(int)
        rows, cols, z = rows[keep], cols[keep], z[keep]
    if not z.size:
        return np.zeros((0, 3))
    return deproject(K, cols.astype(float), rows.astype(float), z).T


def image_array(msg) -> np.ndarray:
    """A sensor_msgs/Image as a 2D array (16UC1 / mono16 -> uint16, 32FC1 -> float32)."""
    enc = msg.encoding.lower()
    big = bool(msg.is_bigendian)
    if enc in ("16uc1", "mono16"):
        dt = np.dtype(">u2" if big else "<u2")
    elif enc == "32fc1":
        dt = np.dtype(">f4" if big else "<f4")
    else:
        raise ValueError(f"unsupported image encoding {msg.encoding!r} (want 16UC1, 32FC1, mono16)")
    a = np.frombuffer(bytes(msg.data), dtype=dt)
    return a.reshape(msg.height, msg.step // dt.itemsize)[:, : msg.width]


def depth_metres(msg) -> np.ndarray:
    """Depth image in metres (16UC1 is mm, 32FC1 is m); 0 / NaN stay invalid."""
    a = image_array(msg).astype(np.float64)
    return a if msg.encoding.lower() == "32fc1" else a * 1e-3


def median_depth(frames) -> np.ndarray:
    """The per-pixel median (m) of depth images of one size over their valid (> 0, finite)
    values; 0 where none is valid. One frame is returned as it is."""
    if len(frames) == 1:
        return frames[0]
    stack = np.stack([np.asarray(f, dtype=np.float64) for f in frames])
    stack = np.where(np.isfinite(stack) & (stack > 0), stack, np.nan)
    valid = np.isfinite(stack).any(axis=0)
    out = np.zeros(stack.shape[1:])
    out[valid] = np.nanmedian(stack[:, valid], axis=0)
    return out


def resample_mask(mask: np.ndarray, shape) -> np.ndarray:
    """Nearest-neighbour `mask` onto an image of `shape` (rows, cols)."""
    if mask.shape == tuple(shape):
        return mask
    rr = (np.arange(shape[0]) * mask.shape[0] / shape[0]).astype(int)
    cc = (np.arange(shape[1]) * mask.shape[1] / shape[1]).astype(int)
    return mask[rr][:, cc]


# ------------------------------------------------------------------ points -> item


def item_from_points(pts_S, front, *, cls, score, box, stamp_ns, item_id="", nominal=None):
    """(Item, '') from its points in S, or (None, why). `nominal` {cls: (diameter, min height)}
    (m): a round item of that class is that wide and deep (its axis half the diameter behind its
    face) and at least that tall above its measured bottom: the mask's erosion and the grazing
    edges read a 66 mm can 4.8 cm wide and 9.5 cm tall (chair 12-08)."""
    pts_S = np.asarray(pts_S, dtype=float).reshape(-1, 3)
    if len(pts_S) < MIN_POINTS:
        return None, f"only {len(pts_S)} depth points on the {cls}"
    q = to_front(front, pts_S)
    # background seen through the mask's edges: far off the median along the line of sight
    d = q[:, 0]
    med = float(np.median(d))
    mad = 1.4826 * float(np.median(np.abs(d - med)))
    q = q[np.abs(d - med) <= max(0.05, 3.0 * mad)]
    if len(q) < MIN_POINTS:
        return None, f"too few depth points on the {cls} after dropping outliers"
    lo, hi = np.percentile(q, EXTENT_PCT, axis=0)
    face = float(np.percentile(q[:, 0], FRONT_PCT))
    width, tall = float(hi[1] - lo[1]), float(hi[2] - lo[2])
    # a can or a cup is round: as deep as wide, its axis half its width behind its face. Its
    # points can't span more along n than its radius, so more is what lies behind it within the
    # outlier cut (the back wall a can stands against: chair 12-08, can_1 2.5 cm "into" it)
    deep = width if str(cls) in ROUND else max(float(hi[0] - face), width)
    size = (nominal or {}).get(str(cls))
    if size is not None and str(cls) in ROUND:
        deep = width = float(size[0])
        tall = max(tall, float(size[1]))
    c = np.array([face + deep / 2.0, (lo[1] + hi[1]) / 2.0, float(lo[2]) + tall / 2.0])
    return Item(
        item_id=item_id,
        cls=str(cls),
        score=float(score),
        center=tuple(float(v) for v in from_front(front, c)),
        size=(deep, width, tall),
        depth=face,
        lateral=float(c[1]),
        height=float(c[2]),
        bottom=float(lo[2]),
        box=tuple(float(v) for v in box),
        stamp_ns=int(stamp_ns),
    ), ""


# the back wall from the look-at's wrist depth (back_wall_depth)
WALL_RANGE_M = (0.1, 2.0)  # camera depth range for the wall's points
WALL_INSET_M = 0.05  # points this far inside the opening's sides, top and bottom (no side walls)
WALL_MIN_DEPTH_M = 0.10  # and this far in from the front
WALL_BIN_M = 0.01
WALL_MIN_POINTS = 200
WALL_PCT = 20.0  # the wall's face: this percentile of the deepest dense cluster (the nearer side)


def back_wall_depth(depth_m, labels, K, T_S_cam, front, stride: int = 3):
    """(the back wall's inner face along n from the front (m) or None, points used, why None) from
    a wrist depth image: the pixels in no item's mask (`labels` 0; None: all) inside the opening
    (WALL_INSET_M in from its sides, top and bottom, WALL_MIN_DEPTH_M behind its plane). The wall
    is the deepest WALL_BIN_M bin holding at least max(30, 2 %) of them (sparse points past it,
    seen through a gap, are not the wall); its face the WALL_PCT percentile of the points from 2
    cm before that bin to 1 cm after it: the nearer side, no space invented."""
    depth_m = np.asarray(depth_m, dtype=float)
    free = np.ones(depth_m.shape, dtype=bool)
    if labels is not None:
        free = resample_mask(np.asarray(labels), depth_m.shape) == 0
    mask = np.zeros_like(free)
    mask[::stride, ::stride] = free[::stride, ::stride]
    T = np.asarray(T_S_cam, dtype=float)
    pts = mask_points(depth_m, mask, K, WALL_RANGE_M, max_points=40000)
    if not len(pts):
        return None, 0, "no depth inside the fridge"
    q = to_front(front, pts @ T[:3, :3].T + T[:3, 3])
    hw = float(front["width"]) / 2.0 - WALL_INSET_M
    hh = float(front["height"]) / 2.0 - WALL_INSET_M
    q = q[(q[:, 0] >= WALL_MIN_DEPTH_M) & (np.abs(q[:, 1]) <= hw) & (np.abs(q[:, 2]) <= hh)]
    if len(q) < WALL_MIN_POINTS:
        return None, len(q), f"only {len(q)} depth points inside the fridge"
    d = q[:, 0]
    edges = np.arange(d.min(), d.max() + WALL_BIN_M, WALL_BIN_M)
    if len(edges) < 2:
        edges = np.array([d.min(), d.min() + WALL_BIN_M])
    counts, edges = np.histogram(d, bins=edges)
    dense = np.nonzero(counts >= max(30, 0.02 * len(d)))[0]
    if not len(dense):
        return None, len(d), "no dense surface inside the fridge"
    lo = edges[dense[-1]]
    near = d[(d >= lo - 0.02) & (d <= lo + WALL_BIN_M + 0.01)]
    return float(np.percentile(near, WALL_PCT)), int(len(near)), ""


COVER_IOU = 0.7  # a detection's box this much on a higher-scored one's is that object again


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def drop_covered(objects, labels, iou: float = COVER_IOU):
    """(kept, covered) of SAM 3's [(mask_id, cls, score, box)]: one object under two prompts is
    two detections, and the label image keeps one id per pixel. Covered: no pixel of its mask
    left in `labels`, or its box at least `iou` on a higher-scored kept one's."""
    present = set(np.unique(np.asarray(labels)).tolist())
    kept, covered = [], []
    for o in sorted(objects, key=lambda o: -o[2]):
        if (o[0] and o[0] not in present) or any(_iou(o[3], k[3]) >= iou for k in kept):
            covered.append(o)
        else:
            kept.append(o)
    return kept, covered


def items_from_masks(
    labels, objects, depth_m, K, T_S_cam, front, *, erode_px, z_range, stamp_ns, nominal=None
):
    """(items, notes) from one detection: `labels` the mask image (mask ids, any size: resampled
    onto the depth's), `objects` [(mask_id, cls, score, box)], `depth_m` aligned to colour (m),
    `K` the depth image's intrinsics, `T_S_cam` the camera's pose in S. Items have no ids yet
    (assign_ids). notes: why each object gave no item. `nominal`: item_from_points'."""
    items, notes = [], []
    labels = resample_mask(np.asarray(labels), depth_m.shape)
    R, t = np.asarray(T_S_cam, dtype=float)[:3, :3], np.asarray(T_S_cam, dtype=float)[:3, 3]
    for mask_id, cls, score, box in objects:
        if not mask_id:
            notes.append(f"{cls}: no mask")
            continue
        raw = labels == mask_id
        if not raw.any():  # covered (drop_covered): logged there, at debug
            continue
        mask = erode(raw, erode_px)
        pts = mask_points(depth_m, mask, K, z_range)
        item, why = item_from_points(
            pts @ R.T + t, front, cls=cls, score=score, box=box, stamp_ns=stamp_ns, nominal=nominal
        )
        if item is None:
            notes.append(why)
        else:
            items.append(item)
    return items, notes


# ------------------------------------------------------------------ which are items


def in_fridge(item: Item, front, min_depth: float, margin: float) -> str:
    """'' if the item is inside the fridge body, else why not. min_depth (m, + = into the fridge):
    how far behind the front plane its face must be; margin (m): how far past the body's sides, top
    and bottom its centre may be."""
    if item.depth < min_depth:
        return (
            f"{item.cls} {item.depth * 100:+.0f} cm from the fridge front: in front of it (the "
            f"door's bins)"
        )
    if abs(item.lateral) > float(front["width"]) / 2.0 + margin:
        return f"{item.cls} {item.lateral * 100:+.0f} cm across: beside the fridge"
    if abs(item.height) > float(front["height"]) / 2.0 + margin:
        return f"{item.cls} {item.height * 100:+.0f} cm up: above or below the fridge"
    return ""


def cut_by_edge(box, width: int, height: int, px: int = EDGE_PX) -> bool:
    """Whether a mask's box (x0, y0, x1, y1) on a width x height image reaches the image's edge:
    the item may run on past it, only part of it seen."""
    x0, y0, x1, y1 = (float(v) for v in box)
    return x0 <= px or y0 <= px or x1 >= width - px or y1 >= height - px


def part_of(part: Item, whole: Item, margin: float = PART_MARGIN_M) -> bool:
    """Whether `part` (seen cut by the image's edge) has its centre inside `whole`'s box grown by
    margin (m) on every side: it is that item, seen only in part."""

    def centre(i):
        return np.array([i.depth + i.size[0] / 2.0, i.lateral, i.height])

    gap = np.abs(centre(part) - centre(whole))
    return bool(np.all(gap <= np.asarray(whole.size, dtype=float) / 2.0 + margin))


SAME_IOU = 0.3  # two same-class boxes on one image overlapping this much (at one depth): one item


def same_object(a: Item, b: Item, merge_m: float) -> bool:
    """Whether two detections are one object: centres within merge_m, or the same class with
    centres within the larger one's radius, or with boxes on the same image overlapping SAME_IOU
    and faces within merge_m in depth (snorlax 12-09: the drinking cup found twice, once with its
    handle, centres 6.8 cm apart, boxes 0.52 IoU, faces 8 mm apart)."""
    gap = float(np.linalg.norm(np.asarray(a.center) - np.asarray(b.center)))
    if gap <= merge_m:
        return True
    if a.cls != b.cls:
        return False
    if gap <= max(a.size[1], b.size[1]) / 2.0:
        return True
    return (
        a.stamp_ns == b.stamp_ns
        and _iou(a.box, b.box) >= SAME_IOU
        and abs(a.depth - b.depth) <= merge_m
    )


def merge(items, merge_m: float) -> list:
    """`items` without duplicates (same_object): the higher score's, its image box grown to the
    union of both (its 3D box stays its own: a cup's centre is its axis, not its handle's)."""
    out = []
    for it in sorted(items, key=lambda i: -i.score):
        k = next((k for k, o in enumerate(out) if same_object(it, o, merge_m)), None)
        if k is None:
            out.append(it)
        elif it.stamp_ns == out[k].stamp_ns:
            a, b = out[k].box, it.box
            box = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
            out[k] = replace(out[k], box=box)
    return out


def assign_ids(items, taken=()) -> list:
    """`items` with ids "<class>_<n>" (spaces as underscores), n counting from 1 per class,
    skipping ids in `taken`."""
    used, out = set(taken), []
    for it in items:
        base, k = it.cls.strip().replace(" ", "_"), 1
        while f"{base}_{k}" in used:
            k += 1
        used.add(f"{base}_{k}")
        out.append(replace(it, item_id=f"{base}_{k}"))
    return out


def missing(expected, seen, match_m: float) -> list:
    """The ids of `expected` items with no item of `seen` within match_m of its centre."""
    seen_c = [np.asarray(s.center) for s in seen]
    return [
        e.item_id
        for e in expected
        if all(np.linalg.norm(np.asarray(e.center) - c) > match_m for c in seen_c)
    ]


# ------------------------------------------------------------------ onto an image


def corners(item: Item, front) -> np.ndarray:
    """The 8 corners of the item's box in S (8 x 3)."""
    _, B = front_basis(front)
    h = np.asarray(item.size, dtype=float) / 2.0
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], dtype=float)
    return np.asarray(item.center, dtype=float) + (signs * h) @ B.T


def project_box(item: Item, front, T_cam_S, K, min_z: float = 0.02):
    """The item's 3D box on an image (x0, y0, x1, y1) px: T_cam_S takes S to the camera's optical
    frame, K its intrinsics. None when any corner is behind (or within min_z of) the camera."""
    T = np.asarray(T_cam_S, dtype=float)
    p = corners(item, front) @ T[:3, :3].T + T[:3, 3]
    if float(p[:, 2].min()) < min_z:
        return None
    u = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2]
    v = K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]
    return (float(u.min()), float(v.min()), float(u.max()), float(v.max()))
