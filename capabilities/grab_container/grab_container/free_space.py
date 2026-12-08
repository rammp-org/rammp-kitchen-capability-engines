"""The table's free space round the container, from odom3d's /perception/table_clear, and which approach angles
have a clear corridor on it.

/perception/table_clear (rammp-perception odom3d) is, per scene-camera frame, each table's top as two masks: "table
clear" (its clear part: on the top, at least clear_margin_m from anything standing on it) and "table" (the rest of
the visible top), with the table's box (pose, size) in the camera frame. Each mask's pixels are cast onto that
table's top plane (its box's top, in the arm's base frame), into CELL_M cells: free_map.

An approach at `around` degrees round the brim (grasp.approach_yaw: counter-clockwise from the point nearest the
arm's base, seen from above) is free when its corridor is: the strip the gripper sweeps low over the table, from
the brim's edge back CORRIDOR_LENGTH_M along the approach, CORRIDOR_WIDTH_M wide. All of it must be free
(FREE_FRACTION); the container's own disk is left out. A corridor point is free when it is:

- on a cell seen as clear table (and on none seen as not clear); or
- unseen, within BLIND_SPOT_M of the container: the scene camera's blind spot behind and beside the container
  itself (it hides that much of the table), which the gripper reaches into anyway; or
- not clear within OWN_RED_M of the container's centre: the container's own mask and tracked box, with odom3d's
  margin round them and its depth noise, not something beside it; or
- off the table on the arm's side of it: outside the table's box (odom3d's turned box, from table_clear), past its
  near edge -- the side the arm's base is past (off a corner, the one it is farther past) -- and within that
  side's length. That is where the arm comes from, over the edge nearest the chair. The edge is the box's, measured
  along its own axis: unseen table inside the box (behind something standing at the edge, say) is not over the
  edge, and nor is anything past the table's other sides (its end beside a cabinet or a fridge). Within
  EDGE_BAND_M inside the near edge counts too (the grid's cells straddle it), but not within EDGE_END_M of its
  ends, where a cabinet or a fridge can stand right beside the edge.

Anything else is blocked, never assumed free: a cell seen as not clear (something on the table), the table's far
part the camera does not see, and past the table's breadth on either side (a wall, a fridge or a microwave beside
the counter).
"""

import numpy as np

from .grasp import RING_RADIUS_M, Abort, approach_yaw

TABLE_CLEAR_TOPIC = "/perception/table_clear"
CLEAR_CLASS, TOP_CLASS = "table clear", "table"
CELL_M = 0.02  # the free-space grid's cell
STRIDE = 2  # every STRIDE-th mask pixel each way is cast
WAIT_S = 3.0  # for a fresh /perception/table_clear (odom3d computes it only while subscribed)

CORRIDOR_LENGTH_M = 0.25  # back from the brim's edge: the hand and the wrist behind the pinch point at the
#   pre-grasp (10 cm back), which reach 22-26 cm behind the brim (demo-twin: a 15 cm corridor let the wrist into
#   a microwave beside the counter)
CORRIDOR_WIDTH_M = 0.12  # the gripper's body across the approach (fingers stacked vertically, the bracelet ~9 cm),
#   and a margin
CONTAINER_CLEARANCE_M = 0.05  # the container's disk, left out of the corridor: brim radius + this (odom3d marks
#   clear_margin_m = 2 cm round it, its tracked box, not clear; and a cell's rounding)
FREE_FRACTION = 1.0  # of the corridor's samples free: all of them. In demo-twin's cluttered counters (184
#   scenes, a gripper swept along each heading as ground truth) any allowance let a cup, a box or the wall beside
#   the counter clip the corridor's edge: at 95%, 20% of the chosen headings collided; at 100% (and this
#   corridor), 2%, at the cost of refusing a third of those scenes
BLIND_SPOT_M = RING_RADIUS_M + 0.08  # from the container's centre: the camera's blind spot round it, reachable
EDGE_MARGIN_M = 0.01  # a point counts as within a facing side's length by this much
OWN_RED_M = RING_RADIUS_M + 0.06  # from the container's centre: its own not-clear ring (brim, odom3d's 2 cm
#   margin, a cell's rounding, depth noise: gen_1_5's bowl marked cells 13.6 cm out). Not the 16 cm blind spot:
#   demo-twin's cups beside the container fall inside that
EDGE_BAND_M = 0.06  # unseen points this far inside a facing side of the table's box still count as over the edge:
#   odom3d leaves the counter's last few cm before its front edge out of the top (gen_1_5, 18 placements on the
#   microwave counter, 2026-12-07: 2 cm found a free heading in 14 of them over -45..+45, 6 cm in 16)
EDGE_END_M = 0.12  # ... except this close to the side's ends (demo-twin: the fridge bay's post beside the counter)
FREE_KINDS = ("clear", "blind", "near")
# the node's free_space_* parameters set the constants above (corridor, free fraction, blind spot, own ring, edge band
# and ends): node.FREE_SPACE_PARAMS
SWEEP_DEG = (0.0, 90.0)  # the angles round the brim tried, counter-clockwise from the point nearest the arm
#   (negative: clockwise, toward the arm's side of the chair)
STEP_DEG = 15.0


class FreeMap:
    """Clear and not-clear table cells (arm base frame, CELL_M) from one table_clear message."""

    def __init__(self, clear, blocked, tables, boxes=()):
        self.clear, self.blocked, self.tables = clear, blocked, tables  # cell-key sets; [(id, top z)]
        # the tables' boxes seen from above: [(centre (2,), axes (2, 2) as rows, half sizes (2,))]
        self.boxes = list(boxes)

    def on_clear(self, xy):
        """Per point (N, 2): on a cell seen as clear table, and on none seen as not clear."""
        keys = _keys(np.asarray(xy, dtype=float))
        return np.array([k in self.clear and k not in self.blocked for k in keys], dtype=bool)

    def classify(self, xy, c):
        """Per point (N, 2) round a container at `c`: "clear" (seen clear table), "blocked" (seen not clear),
        "blind" (unseen, in the camera's blind spot round the container; or not clear within OWN_RED_M of it), "near"
        (off the table on the arm's side, within its breadth) or "off" (anything else: unseen table, past the
        breadth)."""
        xy = np.asarray(xy, dtype=float)
        keys = _keys(xy)
        out = np.full(len(xy), "off", dtype=object)
        blocked = np.array([k in self.blocked for k in keys], dtype=bool)
        clear = np.array([k in self.clear for k in keys], dtype=bool) & ~blocked
        out[clear], out[blocked] = "clear", "blocked"
        rest = ~clear & ~blocked
        c2 = np.asarray(c, dtype=float)[:2]
        d = np.linalg.norm(xy - c2, axis=1)
        out[blocked & (d < OWN_RED_M)] = "blind"
        blind = rest & (d < BLIND_SPOT_M)
        out[blind] = "blind"
        rest &= ~blind
        if rest.any() and self.boxes:
            ctr, U, half = self._box_under(c2)
            loc = (xy - ctr) @ U.T  # along the box's own axes
            side = _near_side(-ctr @ U.T, half)  # the arm's base is the frame's origin
            for i in np.nonzero(rest)[0]:
                if _over_near_edge(loc[i], side, half):
                    out[i] = "near"
        return out

    def _box_under(self, c2):
        """The table box the container stands on: the one it is inside (or nearest outside of)."""

        def outside(b):
            ctr, U, half = b
            return float(np.linalg.norm(np.maximum(np.abs((c2 - ctr) @ U.T) - half, 0.0)))

        return min(self.boxes, key=outside)

    def free(self, xy, c=None):
        """Per point (N, 2): free for the gripper (classify: clear, blind or near). Without `c`, clear table only."""
        if c is None:
            return self.on_clear(xy)
        return np.isin(self.classify(xy, c), FREE_KINDS)


def _near_side(arm, half):
    """The table box's near edge, as (axis k, sign): the side the arm's base (at `arm`, the box's own axes) is past.
    Off a corner (past two sides), the one it is farther past: the edge it faces most squarely, not the table's end
    beside it, where a cabinet or a fridge stands (demo-twin's counter: the arm 78 cm past its front, 19 cm past
    its end at the fridge bay). None when the arm is over the box."""
    past = [(abs(arm[k]) - half[k], k) for k in (0, 1) if abs(arm[k]) > half[k]]
    if not past:
        return None
    _, k = max(past)
    return k, (1.0 if arm[k] > 0 else -1.0)


def _over_near_edge(a, side, half):
    """A point at `a` (the table box's own axes, from its centre) is over the near edge `side` (_near_side): past it
    and within its length; or within EDGE_BAND_M inside it, away from its ends. Past its ends (a wall, a fridge
    beside the table), past any other side, or deeper inside the box, it is not."""
    if side is None:
        return False
    k, sgn = side
    j = 1 - k
    past, along = sgn * a[k] - half[k], abs(a[j])
    if past > 0.0:
        return along <= half[j] - EDGE_MARGIN_M
    return past >= -EDGE_BAND_M and along <= half[j] - EDGE_END_M


def _quat_matrix(q):
    """The rotation of quaternion q = (x, y, z, w); a zero quaternion (no orientation given) is the identity."""
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
            [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
            [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
        ]
    )


def table_box(R, t, pose, size):
    """A table's box seen from above, in the arm's base frame: (centre (2,), axes (2, 2) as rows, half sizes (2,)),
    from its pose and size in the camera frame (R, t: the camera in the arm's base frame). odom3d's boxes are
    gravity-aligned and turned about z, sized along their own axes."""
    p, q = pose.position, getattr(pose, "orientation", None)
    Rb = R @ _quat_matrix((q.x, q.y, q.z, q.w) if q is not None else (0.0, 0.0, 0.0, 0.0))
    ax = Rb[:2, :2].T  # rows: the box's x and y axes, seen from above
    ax = ax / np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-9)
    return (R @ np.array([p.x, p.y, p.z]) + t)[:2], ax, np.array([size.x, size.y]) / 2


def _keys(xy):
    return [tuple(k) for k in np.floor(xy / CELL_M).astype(np.int64)]


def free_map(msg, K, R, t):
    """The FreeMap of a table_clear message: its masks cast onto each table's top plane. `K` = (fx, fy, cx, cy) of
    the scene camera, (R, t) its pose (the message's frame) in the arm's base frame."""
    clear, blocked, tables, boxes = set(), set(), [], []
    L = msg.label_image
    if not L.height or not L.width:
        return FreeMap(clear, blocked, tables)
    labels = np.frombuffer(bytes(L.data), np.uint16).reshape(L.height, L.step // 2)[:, : L.width]
    fx, fy, cx, cy = K
    for o in msg.objects:
        if o.perception_class not in (CLEAR_CLASS, TOP_CLASS) or not o.mask_id or not o.has_pose:
            continue
        p = o.pose.position
        top = float((R @ np.array([p.x, p.y, p.z]) + t)[2] + o.size.z / 2)  # the box is gravity-aligned
        v, u = np.nonzero(labels[::STRIDE, ::STRIDE] == o.mask_id)
        if not len(u):
            continue
        u, v = u * STRIDE, v * STRIDE
        rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones(len(u))], axis=1) @ R.T
        s = (top - t[2]) / rays[:, 2]
        ok = s > 0
        xy = t[:2] + s[ok, None] * rays[ok, :2]
        (clear if o.perception_class == CLEAR_CLASS else blocked).update(_keys(xy))
        if o.perception_class == CLEAR_CLASS:
            tables.append((o.instance_id, top))
            boxes.append(table_box(R, t, o.pose, o.size))
    return FreeMap(clear, blocked, tables, boxes)


def corridor(c, around_deg):
    """The corridor's sample points (N, 2) for the approach `around_deg` round the brim of a container at `c`: from
    the brim's edge facing the approach back CORRIDOR_LENGTH_M, CORRIDOR_WIDTH_M wide, without the container."""
    yaw = np.radians(approach_yaw(c, around_deg))
    a = np.array([np.cos(yaw), np.sin(yaw)])  # the approach (the way the gripper moves)
    n = np.array([-a[1], a[0]])
    c2 = np.asarray(c, dtype=float)[:2]
    edge = c2 - RING_RADIUS_M * a
    step = CELL_M / 2
    s = np.arange(0.0, CORRIDOR_LENGTH_M + 1e-9, step)
    w = np.arange(-CORRIDOR_WIDTH_M / 2, CORRIDOR_WIDTH_M / 2 + 1e-9, step)
    S, Wd = np.meshgrid(s, w)
    pts = edge - S.ravel()[:, None] * a + Wd.ravel()[:, None] * n
    return pts[np.linalg.norm(pts - c2, axis=1) > RING_RADIUS_M + CONTAINER_CLEARANCE_M]


def sweep(lo=SWEEP_DEG[0], hi=SWEEP_DEG[1], step=STEP_DEG):
    """The angles from lo to hi by step, the farthest from 0 first (the largest turn of the approach): [0, 90] runs
    90 down to 0, [-90, 0] runs -90 up to 0."""
    n = int(np.floor((hi - lo) / step + 1e-9))  # never past hi (round could add a step beyond it)
    return sorted((float(lo + k * step) for k in range(n + 1)), key=lambda a: (-abs(a), -a))


def rank(fm, c, angles):
    """Each angle's corridor: [dict(around, free_fraction, free)], in the order given."""
    out = []
    for around in angles:
        pts = corridor(c, around)
        kinds = fm.classify(pts, c) if len(pts) else np.array([], dtype=object)
        frac = float(np.isin(kinds, FREE_KINDS).mean()) if len(pts) else 0.0
        share = {k: float((kinds == k).mean()) if len(pts) else 0.0 for k in (*FREE_KINDS, "blocked", "off")}
        out.append({"around": around, "free_fraction": frac, "free": frac >= FREE_FRACTION - 1e-9, **share})
    return out


def free_angles(table_clear, camera, c, angles, log, wait_s=WAIT_S, after=None):
    """The approach angles (largest first) whose corridor is on clear table, and every angle's ranking. Abort when
    no table_clear comes (odom3d down) or no angle is free: nothing is assumed free. `after` (time.monotonic()): only
    a table_clear received after it counts (the arm just moved out of the scene camera's view)."""
    msg = table_clear.wait(wait_s, after=after)
    if msg is None:
        raise Abort(f"no {TABLE_CLEAR_TOPIC} -- is odom3d up? (the table's free space picks the approach)")
    R, t = camera._raw_pose_in_base(frame=msg.header.frame_id)
    fm = free_map(msg, camera.intrinsics(), R, t)
    if not fm.clear:
        raise Abort(f"{TABLE_CLEAR_TOPIC} shows no clear table round the container")
    ranked = rank(fm, c, angles)
    log("free space: " + ", ".join(f"{r['around']:+.0f}° {r['free_fraction']:.0%}" for r in ranked))
    free = [r["around"] for r in ranked if r["free"]]
    if not free:
        best = max(ranked, key=lambda r: r["free_fraction"])
        raise Abort(
            f"no clear approach on the table between {min(angles):+.0f}° and {max(angles):+.0f}° round the container "
            f"(best {best['around']:+.0f}°: {best['free_fraction']:.0%} of its corridor free) -- "
            "move what is beside it, or the container"
        )
    return free, ranked
