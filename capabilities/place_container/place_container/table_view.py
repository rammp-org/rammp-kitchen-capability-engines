"""place_here's picker view: the table the scene camera sees, as a coloured point cloud seen from above at an angle,
with where the container fits shaded green and its outline where it will go. Pure numpy/scipy: tested on recorded
frames without ROS.

`fuse(scenes, ...)` takes a few scene-camera frames (spots.Scene, each with the table's masks and `rgb`):
1. the table's plane: a plane fitted to the points under the table's masks of all the frames (spots.TABLE_CLASS,
   and spots.TAKEN_CLASS: the part of the top odom3d's table_clear calls not clear);
2. a top-view grid (`cell`) of where the table is seen and where something stands on it (1.5 cm to 1.5 m above
   the plane: the microwave, the wall, a cup; and the taken part of the top), the hand that holds the container
   left out;
3. the free cells: where the container's centre can go -- its footprint plus `edge_margin` on seen table, plus
   `clearance` from anything on it, within the arm's reach;
4. the spot: the free cell farthest from the table's edges and anything on it (`view.spot`, {x, y, z});
5. the picture: the frames' coloured points (5 mm voxels), free table tinted green, from a virtual camera
   `eye_offset` from the middle of the seen table, looking at it.
`with_ring(view, x, y, radius)` is the picture with the container's outline at (x, y).
`tapped(view, event)` is the spot under a tap on the UI's camera overlay (RunUI.ask's `on_image_tap` event), on the
picker's picture or on the scene camera's image: the free cell nearest the tapped point of the table, within
TAP_SNAP_M.
"""

from types import SimpleNamespace

import numpy as np
from scipy import ndimage

from . import spots

OVERLAY_STREAM = "engine/overlay"  # a tap on this run's own overlay feed: the picker's picture
SCENE_STREAM = "camera/scene/color"  # ... on the scene camera's image, when the user switched the overlay to it
TAP_SNAP_M = 0.03  # a tap this close to where the container fits picks the nearest place it fits (a fingertip)
GREEN = np.array([40.0, 220.0, 90.0])
# The scene camera's depth on a bare table bands by +-3 cm at 1 m, seen from the chair: what is on the table and what is
# the table both use a tolerance that grows with range, as odom3d's table_clear does (rammp-perception core.DEFAULTS)
TOL_NEAR, TOL_GROWTH, TOL_FROM, TOL_MAX = 0.012, 0.1, 0.6, 0.05


def range_tol(rng):
    """The on-the-table height tolerance (m) at range `rng` (m) from the camera."""
    return np.minimum(TOL_NEAR + TOL_GROWTH * np.clip(np.asarray(rng) - TOL_FROM, 0.0, None) ** 2, TOL_MAX)


RING = np.array([255, 230, 60], dtype=np.uint8)
BACKGROUND = 28


def rgb_array(msg):
    """A sensor_msgs/Image of colour (rgb8, bgr8, rgba8, bgra8) -> HxWx3 uint8 RGB."""
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(msg.encoding.lower())
    if channels is None:
        raise ValueError(f"colour encoding {msg.encoding!r} (expected rgb8 or bgr8)")
    img = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, : msg.width * channels]
    img = img.reshape(msg.height, msg.width, channels)[:, :, :3]
    return np.ascontiguousarray(img[:, :, ::-1] if msg.encoding.lower().startswith("bgr") else img)


def _disk(radius_cells):
    r = int(np.ceil(radius_cells))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return (xx**2 + yy**2) <= radius_cells**2


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """4x4 pose of a camera (optical frame: z forward, x right, y down) at `eye` looking at `target`."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = eye
    return T


def project(view, points):
    """Pixels (N, 2) and depth (N,) of base-frame points in the view's picture."""
    pc = np.atleast_2d(np.asarray(points, float)) @ view.Ti[:3, :3].T + view.Ti[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([view.f * pc[:, 0] / z + view.size[0] / 2, view.f * pc[:, 1] / z + view.size[1] / 2], axis=1)
    return uv, z


def fuse(
    scenes,
    footprint_r,
    edge_margin=0.03,
    clearance=0.03,
    reach=(0.5, 1.1),
    max_tilt_deg=3.0,
    exclude=(),
    cell=0.01,
    voxel=0.005,
    inlier_tol=0.012,
    obstacle_h=(0.015, 1.5),
    min_table_points=500,
    size=(800, 500),
    eye_offset=(-0.8, -0.35, 0.6),
    splat=2,
    feasible=None,
    feasible_step=0.05,
    feasible_max=30,
    feasible_radius=0.08,
    feasible_greedy=False,
    feasible_prefer=None,
    feasible_avoid=None,
    feasible_avoid_gap=0.15,
):
    """The picker's view of `scenes` (see the module's docstring). `problem` says why there is nothing to tap."""
    table_pts, frames = [], []
    for sc in scenes:
        pts, idx = spots.cloud(sc.depth_m, sc.K, sc.T)
        ids = [m for c, m in sc.objects if c in (spots.TABLE_CLASS, spots.TAKEN_CLASS) and m]
        on_table = taken = np.zeros(len(pts), bool)
        if sc.labels is not None and ids:
            on_table = np.isin(sc.labels.ravel()[idx], ids)
            taken = np.isin(sc.labels.ravel()[idx], [m for c, m in sc.objects if c == spots.TAKEN_CLASS and m])
        rgb = getattr(sc, "rgb", None)
        colour = rgb.reshape(-1, 3)[idx].astype(float) if rgb is not None else np.full((len(pts), 3), 150.0)
        table_pts.append(pts[on_table])
        frames.append((pts, colour, on_table, taken, np.linalg.norm(pts - sc.T[:3, 3], axis=1)))
    view = SimpleNamespace(problem="", plane=None, tilt_deg=None, inliers=np.zeros((0, 3)), spot=None, image=None)
    if scenes:  # the scene camera, for taps on its image (`tapped`): the newest frame's
        last = scenes[-1]
        view.camera = (last.K, last.T, (last.depth_m.shape[1], last.depth_m.shape[0]))
    table_pts = np.vstack(table_pts) if table_pts else np.zeros((0, 3))
    if len(table_pts) < min_table_points:
        view.problem = "the table's mask covers too little of the scene camera's depth"
        return view
    plane = spots.fit_plane(table_pts, 20.0, inlier_tol)
    if plane is None:
        view.problem = "no flat table surface in the scene camera's depth"
        return view
    height = table_pts[:, 2] - spots.plane_z(plane, table_pts[:, 0], table_pts[:, 1])
    view.plane, view.tilt_deg = plane, spots.tilt_deg(plane)
    view.inliers = table_pts[np.abs(height) < inlier_tol]
    if view.tilt_deg > max_tilt_deg:
        view.problem = (
            f"the table looks {view.tilt_deg:.0f} degrees tilted to the scene camera, so the camera's calibration "
            "(its mount on the chair) is off and a spot from it would be too"
        )
        return view

    # 2. the top-view grid round the seen table
    pad = footprint_r + edge_margin + clearance + 0.1
    lo = view.inliers[:, :2].min(axis=0) - pad
    hi = view.inliers[:, :2].max(axis=0) + pad
    shape = tuple(int(n) for n in np.ceil((hi - lo) / cell).astype(int) + 1)
    seen, blocked = np.zeros(shape, np.int32), np.zeros(shape, np.int32)
    top = np.zeros(shape)  # the highest obstacle point over the table plane per cell (scene_boxes' heights)
    cloud_p, cloud_c = [], []
    for pts, colour, on_table, taken, rng in frames:
        h = pts[:, 2] - spots.plane_z(plane, pts[:, 0], pts[:, 1])
        ij = np.floor((pts[:, :2] - lo) / cell).astype(int)
        inside = (ij >= 0).all(axis=1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
        tol = np.maximum(range_tol(rng), inlier_tol)
        tbl = inside & on_table & (np.abs(h) < tol)
        obst = inside & (((h > np.maximum(obstacle_h[0], 1.5 * tol)) & (h < obstacle_h[1])) | taken)
        for x, y, r in exclude:
            obst &= np.hypot(pts[:, 0] - x, pts[:, 1] - y) > r
        np.add.at(seen, (ij[tbl, 0], ij[tbl, 1]), 1)
        np.add.at(blocked, (ij[obst, 0], ij[obst, 1]), 1)
        np.maximum.at(top, (ij[obst, 0], ij[obst, 1]), h[obst])
        near = inside & (h > -0.4) & (h < 0.7)
        cloud_p.append(pts[near])
        cloud_c.append(colour[near])
    table = ndimage.binary_closing(seen > 0, np.ones((5, 5), bool))  # the gaps between depth rows at grazing view
    obstacles = blocked >= 3  # flying pixels
    # unseen table enclosed by the table, or by the table and what stands on it (no depth on a patch of it, the shadow
    # behind an object): table. What stands on it stays an obstacle; past the table's edges stays unseen
    table = table | (ndimage.binary_fill_holes(table | obstacles) & ~obstacles)
    on = ndimage.binary_erosion(table, _disk((footprint_r + edge_margin) / cell), border_value=0)
    clear = ~ndimage.binary_dilation(obstacles, _disk((footprint_r + clearance) / cell))
    gx, gy = np.meshgrid(
        lo[0] + (np.arange(shape[0]) + 0.5) * cell, lo[1] + (np.arange(shape[1]) + 0.5) * cell, indexing="ij"
    )
    r = np.hypot(gx, gy)
    free = on & clear & (r >= reach[0]) & (r <= reach[1])
    view.lo, view.cell, view.free, view.table, view.obstacles = lo, cell, free, table, obstacles
    view.obstacle_top = np.where(obstacles, top, 0.0)
    view.checked = []
    if feasible is not None and free.any():  # 3b. only where the arm can put the container down
        ii, jj = np.nonzero(free)
        step = feasible_step
        while True:  # a grid of samples over the free cells, coarser until there are at most feasible_max
            key = np.floor(np.stack([gx[ii, jj], gy[ii, jj]], 1) / step).astype(int)
            _, first = np.unique(key, axis=0, return_index=True)
            if len(first) <= feasible_max:
                break
            step *= 1.25
        sx, sy = gx[ii[first], jj[first]], gy[ii[first], jj[first]]
        if feasible_greedy and feasible_prefer is not None:  # nearest the preferred spot first: it exactly if free,
            px, py = float(feasible_prefer[0]), float(feasible_prefer[1])  # else the free cell nearest it
            pi, pj = int(np.floor((px - lo[0]) / cell)), int(np.floor((py - lo[1]) / cell))
            if not (0 <= pi < free.shape[0] and 0 <= pj < free.shape[1] and free[pi, pj]):
                k = int(np.argmin(np.hypot(gx[ii, jj] - px, gy[ii, jj] - py)))
                px, py = float(gx[ii[k], jj[k]]), float(gy[ii[k], jj[k]])
            sx, sy = np.r_[px, sx], np.r_[py, sy]
            order = list(np.argsort(np.hypot(sx - px, sy - py), kind="stable"))
        elif feasible_greedy and feasible_avoid is not None and len(feasible_avoid):
            # the spots that leave the container's edge feasible_avoid_gap from those points first, nearest the arm's
            # base; then the rest, the most room from them first
            av = np.asarray(feasible_avoid, float)[:, :2]
            gap = np.array([np.hypot(av[:, 0] - x, av[:, 1] - y).min() for x, y in zip(sx, sy, strict=True)])
            gap -= footprint_r
            far = gap >= feasible_avoid_gap
            order = list(np.flatnonzero(far)[np.argsort(np.hypot(sx[far], sy[far]))])
            order += list(np.flatnonzero(~far)[np.argsort(-gap[~far])])
        elif feasible_greedy:  # nearest the arm's base first: the filter stops at the first spot that plans
            order = list(np.argsort(np.hypot(sx, sy)))
        else:  # spread out: the roomiest first, then each next one the farthest from those already in the order
            room = ndimage.distance_transform_edt(free)[ii[first], jj[first]]
            order, d = [int(np.argmax(room))], np.full(len(sx), np.inf)
            while len(order) < len(sx):
                last = order[-1]
                d = np.minimum(d, np.hypot(sx - sx[last], sy - sy[last]))
                d[order] = -1.0
                order.append(int(np.argmax(d)))
        sx, sy = sx[order], sy[order]
        answers = list(feasible(sx, sy, spots.plane_z(plane, sx, sy)))
        ok = np.array([bool(a and a[0]) for a in answers], bool)
        view.checked = [
            (float(x), float(y), None if a is None else bool(a[0]), "" if a is None else a[1])
            for x, y, a in zip(sx, sy, answers, strict=False)
        ]
        # each free cell takes the answer of the nearest checked sample within feasible_radius; none near: not green
        checked = np.array([a is not None for a in answers], bool)
        near_ok = np.zeros(shape, bool)
        if checked.any():
            cx, cy, cok = sx[checked], sy[checked], ok[checked]
            fi, fj = np.nonzero(free)
            dd = np.hypot(gx[fi, fj][:, None] - cx[None], gy[fi, fj][:, None] - cy[None])
            k = np.argmin(dd, axis=1)
            take = (dd[np.arange(len(fi)), k] <= feasible_radius) & cok[k]
            near_ok[fi[take], fj[take]] = True
        free = free & near_ok
        view.free = free
        # the spots that planned, exactly: with feasible_greedy the place goes to one of these, not a cell beside it
        view.ok_spots = [(float(x), float(y)) for x, y, a in zip(sx, sy, answers, strict=False) if a and a[0]]
        if not free.any():
            view.problem = "the arm can't put the container down anywhere it fits on the table from where it is now"
    if feasible_greedy and getattr(view, "ok_spots", None):  # 4. greedy: the spot that planned, exactly
        x, y = view.ok_spots[0]
        view.spot = dict(x=round(x, 4), y=round(y, 4), z=float(spots.plane_z(plane, x, y)))
    elif free.any():  # 4. the free cell with the most room round it
        room = ndimage.distance_transform_edt(free)
        a, b = np.unravel_index(np.argmax(room), room.shape)
        x, y = float(gx[a, b]), float(gy[a, b])
        view.spot = dict(x=round(x, 4), y=round(y, 4), z=float(spots.plane_z(plane, x, y)))

    # 5. the picture: the fused points, free table tinted
    p, c = np.vstack(cloud_p), np.vstack(cloud_c)
    key = np.floor(p / voxel).astype(np.int64)
    flat = key[:, 0] * 2**42 + key[:, 1] * 2**21 + key[:, 2]
    _, inv, count = np.unique(flat, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    vp, vc = np.zeros((len(count), 3)), np.zeros((len(count), 3))
    np.add.at(vp, inv, p)
    np.add.at(vc, inv, c)
    vp, vc = vp / count[:, None], vc / count[:, None]
    ij = np.floor((vp[:, :2] - lo) / cell).astype(int)
    inside = (ij >= 0).all(axis=1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    tint = np.zeros(len(vp), bool)
    tint[inside] = free[ij[inside, 0], ij[inside, 1]]
    tint &= np.abs(vp[:, 2] - spots.plane_z(plane, vp[:, 0], vp[:, 1])) < 0.015
    vc[tint] = 0.55 * vc[tint] + 0.45 * GREEN
    # framed on the seen table in reach: its middle in the middle, the focal length so it fills the picture
    rt = np.hypot(view.inliers[:, 0], view.inliers[:, 1])
    framed = view.inliers[(rt >= reach[0] - 0.1) & (rt <= reach[1] + 0.1)]
    framed = framed if len(framed) >= min_table_points else view.inliers
    target = 0.5 * (np.percentile(framed[:, :2], 2, axis=0) + np.percentile(framed[:, :2], 98, axis=0))
    target = np.array([*target, float(spots.plane_z(plane, *target))])
    view.size, view.f = tuple(int(v) for v in size), 1.0
    view.T = look_at(target + np.asarray(eye_offset, float), target)
    view.Ti = np.linalg.inv(view.T)
    uv, _ = project(view, framed[:: max(1, len(framed) // 5000)])
    spread = np.percentile(uv, 98, axis=0) - np.percentile(uv, 2, axis=0) + 1e-9
    view.f = float(min(0.9 * view.size[0] / spread[0], 0.8 * view.size[1] / spread[1]))
    view.image = _splat(view, vp, vc, splat)
    view.greedy = bool(feasible_greedy)
    _mark_checked(view)

    if view.spot is None and not view.problem:
        view.problem = "no free spot big enough for the container within the arm's reach"
    return view


def tapped(view, event, snap=TAP_SNAP_M):
    """(spot, why) for a tap on the UI's camera overlay (`event`: RunUI.ask's on_image_tap event, `tap_point` [x, y]
    in pixels of its `image_size` [width, height] frame of `stream_id`). spot: {x, y, z} of the free cell (where the
    container's centre can go) nearest the table point under the tap, within `snap`; else None and `why`, in words
    for the user (off the table, not where the container fits, a stream it can't read)."""
    if view.plane is None or getattr(view, "free", None) is None:
        return None, "there is no picture of the table to tap on"
    try:
        u, v = (float(x) for x in event["tap_point"])
        w_img, h_img = (float(x) for x in event["image_size"])
    except (KeyError, TypeError, ValueError):
        return None, "the tap came without a point on the picture"
    stream = event.get("stream_id", OVERLAY_STREAM)
    if stream == OVERLAY_STREAM:  # the picture's virtual camera (fuse step 5): f, centred, square pixels
        w, h = view.size
        u, v = u * w / w_img, v * h / h_img
        ray, eye = view.T[:3, :3] @ np.array([(u - w / 2) / view.f, (v - h / 2) / view.f, 1.0]), view.T[:3, 3]
    elif stream == SCENE_STREAM and getattr(view, "camera", None) is not None:
        K, T, (w, h) = view.camera
        u, v = u * w / w_img, v * h / h_img
        ray, eye = T[:3, :3] @ np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0]), T[:3, 3]
    else:
        return None, f"a tap on {stream!r}, which the picker doesn't read: tap the table's picture"
    a, b, c = view.plane  # z = a x + b y + c: where eye + s ray meets it
    denom = ray[2] - a * ray[0] - b * ray[1]
    if abs(denom) < 1e-9:
        return None, "that tap isn't on the table"
    s = (a * eye[0] + b * eye[1] + c - eye[2]) / denom
    if s <= 0:
        return None, "that tap isn't on the table"
    x, y = float(eye[0] + s * ray[0]), float(eye[1] + s * ray[1])
    ok_spots = getattr(view, "ok_spots", None)
    if ok_spots and getattr(view, "greedy", False):  # only the spots the reach filter saw plan, exactly
        d = [np.hypot(x - ox, y - oy) for ox, oy in ok_spots]
        k = int(np.argmin(d))
        if d[k] <= 0.08:
            ox, oy = ok_spots[k]
            return dict(x=round(ox, 4), y=round(oy, 4), z=float(spots.plane_z(view.plane, ox, oy))), ""
        return None, "the arm can only put it down at the green spot (checked from where it is now): tap that"
    ij = np.floor((np.array([x, y]) - view.lo) / view.cell).astype(int)
    inside = (ij >= 0).all() and ij[0] < view.free.shape[0] and ij[1] < view.free.shape[1]
    r = int(np.ceil(snap / view.cell))
    a0, b0 = ij - r
    win = view.free[max(a0, 0) : max(ij[0] + r + 1, 0), max(b0, 0) : max(ij[1] + r + 1, 0)]
    if win.size and win.any():
        ii, jj = np.nonzero(win)
        ii, jj = ii + max(a0, 0), jj + max(b0, 0)
        cx = view.lo[0] + (ii + 0.5) * view.cell
        cy = view.lo[1] + (jj + 0.5) * view.cell
        d = np.hypot(cx - x, cy - y)
        k = int(np.argmin(d))
        if d[k] <= snap:
            sx, sy = float(cx[k]), float(cy[k])
            return dict(x=round(sx, 4), y=round(sy, 4), z=float(spots.plane_z(view.plane, sx, sy))), ""
    if inside:
        k = max(1, int(np.ceil(0.03 / view.cell)))  # on something standing on the table, or right beside it
        near = view.obstacles[max(ij[0] - k, 0) : ij[0] + k + 1, max(ij[1] - k, 0) : ij[1] + k + 1]
        if view.table[ij[0], ij[1]] or near.any():
            return None, "the container doesn't fit there (green is where it fits)"
    return None, "that tap isn't on the table"


def _mark_checked(view):
    """The reach filter's samples on the picture: a green dot where the place plans, a red cross where it doesn't, a
    grey dot where it ran out of time."""
    for x, y, ok, _ in getattr(view, "checked", []):
        (uv,), _ = project(view, [[x, y, float(spots.plane_z(view.plane, x, y))]])
        u, v = int(round(uv[0])), int(round(uv[1]))
        h, w = view.image.shape[:2]
        for du in range(-4, 5):
            for dv in range(-4, 5):
                a, b = u + du, v + dv
                if not (0 <= a < w and 0 <= b < h):
                    continue
                if ok is None and du * du + dv * dv <= 9:
                    view.image[b, a] = (150, 150, 150)
                elif ok and du * du + dv * dv <= 12:
                    view.image[b, a] = (30, 200, 60)
                elif ok is False and (abs(du) == abs(dv)):
                    view.image[b, a] = (230, 40, 40)


def _splat(view, points, colours, splat):
    """The points drawn far to near (nearer ones win), each a (2 splat + 1) pixel square."""
    uv, z = project(view, points)
    w, h = view.size
    image = np.full((h, w, 3), BACKGROUND, np.uint8)
    keep = (z > 0.05) & np.isfinite(uv).all(axis=1)
    order = np.argsort(-z[keep])
    u = np.round(uv[keep][order, 0]).astype(int)
    v = np.round(uv[keep][order, 1]).astype(int)
    col = np.clip(colours[keep][order], 0, 255).astype(np.uint8)
    for du in range(-splat, splat + 1):
        for dv in range(-splat, splat + 1):
            a, b = u + du, v + dv
            m = (a >= 0) & (a < w) & (b >= 0) & (b < h)
            image[b[m], a[m]] = col[m]
    return image


def with_ring(view, x, y, radius, width=3):
    """The view's picture with the container's outline (a circle of `radius` on the table) at (x, y)."""
    image = view.image.copy()
    z = float(spots.plane_z(view.plane, x, y)) + 0.003
    a = np.linspace(0, 2 * np.pi, 720)
    uv, depth = project(view, np.stack([x + radius * np.cos(a), y + radius * np.sin(a), np.full_like(a, z)], 1))
    uv = uv[depth > 0.05]
    h, w = image.shape[:2]
    for du in range(-(width // 2), width // 2 + 1):
        for dv in range(-(width // 2), width // 2 + 1):
            u = np.round(uv[:, 0]).astype(int) + du
            v = np.round(uv[:, 1]).astype(int) + dv
            m = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            image[v[m], u[m]] = RING
    return image


SCENE_TABLE_THICK_M = 0.04  # the table as a slab this thick under its top (cuRobo pads it)
SCENE_OBJECT_MIN_CELLS = 2  # an obstacle blob of fewer cells is noise, not a box
SCENE_OBJECT_MAX_M = 0.6  # an object's box at most this tall over the table (an arm or a person over it is not one)
SCENE_MAX_BOXES = 24


def scene_boxes(view, top_drop=0.005):
    """The table and what stands on it as cuRobo boxes (set_obstacles' dicts, arm_mount), from a fuse() view: the
    table's seen cells as one slab its top `top_drop` under the plane (the place's own lowering meets the table, not
    the planner), each connected blob of obstacle cells a box from the plane up to its highest point. Axis-aligned in
    arm_mount, so a turned table's slab is a little larger than the table. [] without a table."""
    if view.plane is None or getattr(view, "table", None) is None or not view.table.any():
        return []
    cell, lo = view.cell, np.asarray(view.lo, float)

    def extent(mask):
        ii, jj = np.nonzero(mask)
        x0, x1 = lo[0] + ii.min() * cell, lo[0] + (ii.max() + 1) * cell
        y0, y1 = lo[1] + jj.min() * cell, lo[1] + (jj.max() + 1) * cell
        return x0, x1, y0, y1

    x0, x1, y0, y1 = extent(view.table)
    zt = float(spots.plane_z(view.plane, (x0 + x1) / 2, (y0 + y1) / 2)) - top_drop
    boxes = [
        dict(
            name="table",
            position=[(x0 + x1) / 2, (y0 + y1) / 2, zt - SCENE_TABLE_THICK_M / 2],
            dims=[x1 - x0, y1 - y0, SCENE_TABLE_THICK_M],
        )
    ]
    labels, n = ndimage.label(view.obstacles, np.ones((3, 3), bool))
    blobs = []
    for k in range(1, n + 1):
        m = labels == k
        if m.sum() >= SCENE_OBJECT_MIN_CELLS:
            blobs.append((m.sum(), m))
    for i, (_, m) in enumerate(sorted(blobs, key=lambda b: -b[0])[: SCENE_MAX_BOXES - 1]):
        bx0, bx1, by0, by1 = extent(m)
        height = float(min(np.max(view.obstacle_top[m]), SCENE_OBJECT_MAX_M))
        if height <= 0:
            continue
        zb = float(spots.plane_z(view.plane, (bx0 + bx1) / 2, (by0 + by1) / 2))
        boxes.append(
            dict(
                name=f"on_table_{i}",
                position=[(bx0 + bx1) / 2, (by0 + by1) / 2, zb + height / 2],
                dims=[bx1 - bx0, by1 - by0, height],
            )
        )
    return boxes
