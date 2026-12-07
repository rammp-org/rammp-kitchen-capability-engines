"""The table's free space round the container, from odom3d's /perception/table_clear, and which approach angles
have a clear corridor on it.

/perception/table_clear (rammp-perception odom3d) is, per scene-camera frame, each table's top as two masks: "table
clear" (its clear part: on the top, at least clear_margin_m from anything standing on it) and "table" (the rest of
the visible top), with the table's box (pose, size) in the camera frame. Each mask's pixels are cast onto that
table's top plane (its box's top, in the arm's base frame), into CELL_M cells: free_map.

An approach at `around` degrees round the brim (grasp.approach_yaw: counter-clockwise from the point nearest the
arm's base, seen from above) is free when its corridor is: the strip the gripper sweeps low over the table, from
the brim's edge back CORRIDOR_LENGTH_M along the approach, CORRIDOR_WIDTH_M wide. At least FREE_FRACTION of it
must lie on clear table; the container's own disk is left out. Only clear table counts as free: a corridor off the
table's edge (a wall, a fridge beside it) or over a part the camera does not see is blocked, never assumed free.
"""

import numpy as np

from .grasp import RING_RADIUS_M, Abort, approach_yaw

TABLE_CLEAR_TOPIC = "/perception/table_clear"
CLEAR_CLASS, TOP_CLASS = "table clear", "table"
CELL_M = 0.02  # the free-space grid's cell
STRIDE = 2  # every STRIDE-th mask pixel each way is cast
WAIT_S = 3.0  # for a fresh /perception/table_clear (odom3d computes it only while subscribed)

CORRIDOR_LENGTH_M = 0.15  # back from the brim's edge: the pre-grasp's 10 cm and the fillet's last straight
CORRIDOR_WIDTH_M = 0.10  # the gripper's body across the approach (fingers stacked vertically), and a margin
CONTAINER_CLEARANCE_M = 0.05  # the container's disk, left out of the corridor: brim radius + this (odom3d marks
#   clear_margin_m = 2 cm round it, its tracked box, not clear; and a cell's rounding)
FREE_FRACTION = 0.95  # of the corridor's samples on clear table
SWEEP_DEG = (0.0, 90.0)  # the angles round the brim tried, counter-clockwise from the point nearest the arm
#   (negative: clockwise, toward the arm's side of the chair)
STEP_DEG = 15.0


class FreeMap:
    """Clear and not-clear table cells (arm base frame, CELL_M) from one table_clear message."""

    def __init__(self, clear, blocked, tables):
        self.clear, self.blocked, self.tables = clear, blocked, tables  # cell-key sets; [(id, top z)]

    def free(self, xy):
        """Per point (N, 2): on a cell seen as clear table, and on none seen as not clear."""
        keys = _keys(np.asarray(xy, dtype=float))
        return np.array([k in self.clear and k not in self.blocked for k in keys], dtype=bool)


def _keys(xy):
    return [tuple(k) for k in np.floor(xy / CELL_M).astype(np.int64)]


def free_map(msg, K, R, t):
    """The FreeMap of a table_clear message: its masks cast onto each table's top plane. `K` = (fx, fy, cx, cy) of
    the scene camera, (R, t) its pose (the message's frame) in the arm's base frame."""
    clear, blocked, tables = set(), set(), []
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
    return FreeMap(clear, blocked, tables)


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
        frac = float(fm.free(pts).mean()) if len(pts) else 0.0
        out.append({"around": around, "free_fraction": frac, "free": frac >= FREE_FRACTION})
    return out


def free_angles(table_clear, camera, c, angles, log, wait_s=WAIT_S):
    """The approach angles (largest first) whose corridor is on clear table, and every angle's ranking. Abort when
    no table_clear comes (odom3d down) or no angle is free: nothing is assumed free."""
    msg = table_clear.wait(wait_s)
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
            f"(best {best['around']:+.0f}°: {best['free_fraction']:.0%} of its corridor on clear table) -- "
            "move what is beside it, or the container"
        )
    return free, ranked
