"""place_here's picker from a preplanned map: the spots on the counter where the place plans, worked out offline by the
place's own planning (tools/preplan.py: _place_level's dry run on the arm's model, from the start pose the grab leaves
the arm in, at the counter's height), shown live over the scene camera's image of the table.

Nothing is planned while the user picks. The table is measured once, from a few frames together (`fused`: one frame's
depth of a bare table is off by centimetres, differently each time), and held while the user picks (`look`):
1. the table: a plane fitted to the depth points near the map's table height over the map's area; refused (`problem`)
   if it is tilted (the camera's calibration is off) or not at the height the map was planned for;
2. the pickable spots: the map's spots that planned, with the container's whole footprint plus `edge_margin` on the
   table (`whole`: the table's outline, so gaps in the depth and things on it take nothing off it). What stands on the
   table is not checked: the user picks the spot; the arm's collisions (with the chair and the person in it) are the
   map's and, at Place here, cuRobo's.
`moved` tells whether a newer measurement still has the table where the held one had it.
`render` is the camera's image cropped to the map's area: the table where a pickable spot is in full colour with a
white outline, the rest dimmed, the container's outline where the user tapped. `tapped` maps a tap on that picture
(or on the scene camera's own image) to the nearest pickable spot. Pure numpy/scipy: tested on recorded frames.
"""

import copy
import hashlib
import io
import json
import lzma
import pickle
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, Delaunay

from . import spots, table_view

OVERLAY_STREAM, SCENE_STREAM = table_view.OVERLAY_STREAM, table_view.SCENE_STREAM
RING_OK = np.array([255, 220, 40], np.uint8)
RING_BAD = np.array([235, 60, 50], np.uint8)
OUTLINE = np.array([255, 255, 255], np.uint8)
EDGE_M = 0.02  # a table top's front edge, seen from in front, is at most this much of its thickness unlike the top
TOP_M = 1.8  # m along the ray: the table's top is looked for by its colour this far
NEAR_M = 0.6  # m along the ray: nearer, the scene camera's depth has holes and wrong values
STANDS_M = 0.06  # a pixel this far (m) over the table shows something standing on it (the bare table's depth: +-3 cm)
SHIFT_PX = 4  # ... and their pictures (of 640 across) are at most this far apart: 1.5 cm at 1 m, 4 cm at 3 m
SAME_OVERLAP = 0.7  # two measurements of one table share at least this much of their pickable spots
DIM = 0.35  # brightness of what can't be picked (greyscale)
OUT_SIZE = (960, 600)  # the overlay picture (w, h)
# what reading a missing, truncated or foreign map or plan raises
UNREADABLE = (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, lzma.LZMAError, pickle.UnpicklingError)
# The fixed hand (look's `hand_deg`, the node's place_fixed_hand): only the map's spots whose stored plan came in with
# the hand within HAND_TOL_DEG of it are offered (grab_container's fixed grasp_around_deg, which just works, for the
# place), and of those only the ones with nothing standing in the hand's way: the container's own footprint, and the
# strip the hand and the wrist are in low over the table, CORRIDOR_LENGTH_M back from the container's edge along the
# hand, CORRIDOR_WIDTH_M across (grab_container's free_space.py corridor, but shorter: the place carries level and
# lowers straight down, so only the hand and the wrist behind the lip come down near the table, ~15 cm; grab's 25 cm
# is its sweep in along the table). Only what the depth shows standing ON the table counts: the arm hovering over it,
# people beside it and unseen table (behind something, the camera's blind spot) do not block (2026-12-11 bag: with
# them, the corridor back toward the arm hit the arm's own wrist on 568 of the ~600 -30 deg spots).
HAND_TOL_DEG = 8.0
STANDS_ON_M = 0.05  # something stands on the table when the depth sees it within this of the top (the arm doesn't)
STANDS_MIN_M = 0.03  # ... and rising at least this far over it (cups, holders: 6-19 cm; the near edge's noise: 1-3 cm)
CORRIDOR_LENGTH_M = 0.15
CORRIDOR_WIDTH_M = 0.12
# the node's parameters a plan depends on (beside go_to_speed_scale): a stored plan runs only with its own
PLAN_PARAMS = ("tip_past_tool", "pitch_deg", "lower_from", "back_out_back_m", "back_out_up_m")


class _PlainUnpickler(pickle.Unpickler):
    """encode()'s plans hold plain Python values only: a file naming anything else is not one, and runs nothing."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"not a stored plan: it names {module}.{name}")


class PlaceMap:
    """A preplanned map: a directory (tools/preplan.py) with map.npz -- x, y (m, arm_mount) of grid spots, ok (the place
    plans there), hand (the hand direction that planned), q0 (rad, the start it was planned from), table_z (the
    place's table_z, the bias included), step (m), route (the points the carry goes through, level_path.through's, as
    JSON; "": straight there) -- and plans/<i>.pkl.xz, spot i's plan exactly as it was checked (node._plan_level_sim's
    namespace)."""

    def __init__(self, path):
        path = Path(path)
        d = np.load(path / "map.npz", allow_pickle=False)
        self.path = str(path)
        self.id = _file_id(path / "map.npz")
        self.x, self.y = np.asarray(d["x"], float), np.asarray(d["y"], float)
        self.ok = np.asarray(d["ok"], bool)
        self.hand = np.asarray(d["hand"]).astype(str)
        self.q0 = np.asarray(d["q0"], float)
        self.table_z = float(d["table_z"])
        self.step = float(d["step"])
        # what its plans were made with (tools/preplan.py): None in a map from before they were recorded, which no
        # stored plan of runs from (node._stored_plan)
        self.speed = float(d["speed"]) if "speed" in d.files else None
        self.chair_id = str(d["chair_id"]) if "chair_id" in d.files else None
        self.urdf_id = str(d["urdf_id"]) if "urdf_id" in d.files else None
        # PLAN_PARAMS' values; {}: a map from before they were recorded, always planned with the node's defaults
        self.params = json.loads(str(d["params"])) if "params" in d.files else {}
        if not self.ok.any():
            raise ValueError(f"{path}: no spot in the map plans")
        # the grid as a lookup table: cell (i, j) -> spot index (-1: none), so a point finds its spot in O(1)
        self.x0, self.y0 = float(self.x.min()), float(self.y.min())
        ii, jj = self.cell(self.x, self.y)
        self.grid = np.full((ii.max() + 1, jj.max() + 1), -1, int)
        self.grid[ii, jj] = np.arange(len(self.x))
        self._plans = {}  # spot index -> its decoded plan, kept once loaded
        self._routes = np.asarray(d["route"]).astype(str) if "route" in d.files else None

    def route(self, i):
        """The points the carry to spot i goes through, as level_path.through takes them ([]: straight there)."""
        text = "" if self._routes is None else str(self._routes[int(i)])
        return [[float(c) for c in v] for v in json.loads(text)] if text else []

    def cell(self, x, y):
        """Grid cell (i, j) nearest (x, y) (arrays: element-wise)."""
        return (
            np.round((np.asarray(x, float) - self.x0) / self.step).astype(int),
            np.round((np.asarray(y, float) - self.y0) / self.step).astype(int),
        )

    def at(self, x, y):
        """Index of the grid spot nearest (x, y), -1 off the grid (arrays: element-wise)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        fin = np.isfinite(x) & np.isfinite(y)
        i, j = self.cell(np.where(fin, x, self.x0), np.where(fin, y, self.y0))
        inside = fin & (i >= 0) & (i < self.grid.shape[0]) & (j >= 0) & (j < self.grid.shape[1])
        out = np.full(np.shape(x), -1, int)
        out[inside] = self.grid[i[inside], j[inside]]
        return out

    def plan(self, i):
        """Spot i's stored plan (a fresh copy: the caller may change it), or None when the map has none for it.
        Read from disk once, then kept. ValueError when the map on disk is no longer the one loaded (its plans are
        for other spots)."""
        i = int(i)
        if i not in self._plans:
            f = Path(self.path) / "plans" / f"{i}.pkl.xz"
            if not f.exists():
                return None
            if _file_id(Path(self.path) / "map.npz") != self.id:
                raise ValueError("the map on disk was replaced since this node loaded it: restart the node")
            self._plans[i] = lzma.decompress(f.read_bytes())
        return decode(_PlainUnpickler(io.BytesIO(self._plans[i])).load())

    def start_off_deg(self, q):
        """The largest joint difference (deg, continuous joints wrapped) between q and the map's start."""
        d = (np.asarray(q, float)[: len(self.q0)] - self.q0 + np.pi) % (2 * np.pi) - np.pi
        return float(np.degrees(np.max(np.abs(d))))

    def bounds(self, pad=0.0):
        return (self.x.min() - pad, self.y.min() - pad), (self.x.max() + pad, self.y.max() + pad)


def _file_id(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load(path):
    return PlaceMap(Path(path))


def chair_id(chair_dir, layers):
    """The chair and user boxes the plans are checked against (the layer files level_path.Chair reads), as an id."""
    return hashlib.sha256(
        b"".join((Path(chair_dir) / f"layer_mebot_{n}.yaml").read_bytes() for n in layers)
    ).hexdigest()[:16]


def urdf_id(text):
    """The arm model a plan's joints mean something in, as an id: every joint (type, parent, child, origin, axis,
    limits) and every link's collision shapes (mesh file names, not their paths: the same model resolves its meshes
    elsewhere offline), so a different URDF file of the same model gets the same id."""
    import xml.etree.ElementTree as ET

    def num(el, attr, default="0 0 0"):
        return [round(float(v), 6) for v in (el.get(attr, default) if el is not None else default).split()]

    robot = ET.fromstring(text)
    joints = []
    for j in robot.findall("joint"):
        lim = j.find("limit")
        joints.append(
            [
                j.get("name"),
                j.get("type"),
                j.find("parent").get("link"),
                j.find("child").get("link"),
                num(j.find("origin"), "xyz"),
                num(j.find("origin"), "rpy"),
                num(j.find("axis"), "xyz", "1 0 0") if j.find("axis") is not None else None,
                None if lim is None else [round(float(lim.get(a, "nan")), 6) for a in ("lower", "upper")],
            ]
        )
    links = []
    for link in robot.findall("link"):
        shapes = []
        for c in link.findall("collision"):
            g = c.find("geometry")
            for shape in list(g) if g is not None else []:
                attrs = {k: (Path(v).name if k == "filename" else v) for k, v in sorted(shape.attrib.items())}
                shapes.append([shape.tag, attrs, num(c.find("origin"), "xyz"), num(c.find("origin"), "rpy")])
        links.append([link.get("name"), shapes])
    blob = json.dumps([sorted(joints, key=lambda x: x[0]), sorted(links, key=lambda x: x[0])], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def whole_turns(q0, q):
    """The whole turns (rad, per joint) from q0 that q's joints read, as the driver reports them: a continuous joint
    at the same angle may read a turn or more away, and a stored plan run as it is would unwind it."""
    q0 = np.asarray(q0, float)
    return 2 * np.pi * np.round((np.asarray(q, float)[: len(q0)] - q0) / (2 * np.pi))


def turned_by(p, turns):
    """A stored plan (node._plan_level_sim's namespace) with `turns` (whole_turns) added to its joints: the same
    places. Changes `p`, and returns it."""
    p.knots = [np.asarray(q, float) + turns for q in p.knots]
    p.line, p.descent = ((z, np.asarray(q, float) + turns) for z, q in (p.line, p.descent))
    p.approach = [(name, np.asarray(q, float) + turns) for name, q in p.approach]
    for name in ("carry", "appr", "back"):
        if getattr(p, name) is not None:
            t, q, qd = getattr(p, name)
            setattr(p, name, (t, np.asarray(q, float) + turns, qd))
    return p


def encode(obj):
    """A plan (node._plan_level_sim's namespace) as plain Python: arrays as ("__nd__", dtype, shape, bytes), so it
    loads with any numpy (the maps are planned offline; the robot's numpy is older). The values are exact."""
    if isinstance(obj, SimpleNamespace):
        return ("__ns__", {k: encode(v) for k, v in vars(obj).items()})
    if isinstance(obj, np.ndarray):
        a = np.ascontiguousarray(obj)
        return ("__nd__", a.dtype.newbyteorder("<").str, a.shape, a.astype(a.dtype.newbyteorder("<")).tobytes())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: encode(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return type(obj)(encode(v) for v in obj)
    return obj


def decode(obj):
    if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "__ns__":
        return SimpleNamespace(**{k: decode(v) for k, v in obj[1].items()})
    if isinstance(obj, tuple) and len(obj) == 4 and obj[0] == "__nd__":
        return np.frombuffer(obj[3], dtype=np.dtype(obj[1])).reshape(obj[2]).copy()
    if isinstance(obj, dict):
        return {k: decode(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return type(obj)(decode(v) for v in obj)
    return obj


def fused(scenes):
    """One spots.Scene of several frames from a camera that stands still: each pixel's median depth over the frames
    that have one (none, unless most do), the last frame's colour."""
    last = scenes[-1]
    d = np.sort(np.stack([np.where(s.depth_m > 0, s.depth_m, np.inf) for s in scenes]), axis=0)
    n = np.isfinite(d).sum(axis=0)
    mid = np.take_along_axis(d, np.maximum(n - 1, 0)[None] // 2, axis=0)[0]
    out = copy.copy(last)
    out.depth_m = np.where(n * 2 > len(scenes), mid, 0.0).astype(np.float32)
    return out


def moved(pmap, held, new, k, z_tol=0.03):
    """Why spot k, picked on the `held` view, isn't where the user saw it any more by the `new` one ("": it is)."""
    if new.problem:
        return new.problem
    z = [float(spots.plane_z(v.plane, pmap.x[k], pmap.y[k])) for v in (held, new)]
    both, either = (held.pick & new.pick).sum(), (held.pick | new.pick).sum()
    if held.seen is not None and new.seen is not None and shifted(held.seen, new.seen):
        return "the table or the chair has moved"
    by = np.hypot(pmap.x - pmap.x[k], pmap.y - pmap.y[k]) <= 1.5 * pmap.step  # a spot at the rim comes and goes
    if not new.pick[by].any() or abs(z[1] - z[0]) > z_tol or both < SAME_OVERLAP * either:
        return "the table or the chair has moved"
    return ""


def shifted(a, b, px=SHIFT_PX):
    """Whether picture b (HxWx3) is picture a moved, by more than `px` of its pixels: the camera has moved, with the
    chair. By phase correlation: what moves in a still picture (people, the arm) leaves its peak where it is."""
    f = []
    for image in (a, b):
        grey = image[::2, ::2].astype(np.float32).mean(axis=-1)
        h, w = grey.shape
        f.append(np.fft.rfft2((grey - grey.mean()) * np.hanning(h)[:, None] * np.hanning(w)[None]))
    cross = np.conj(f[0]) * f[1]
    peak = ndimage.gaussian_filter(np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-9), (h, w)), 1.0, mode="wrap")
    v, u = (np.minimum(np.arange(n), n - np.arange(n)) for n in (h, w))
    here = np.hypot(v[:, None], u[None]) * 2 <= px
    return bool(peak[~here].max() > 1.5 * max(peak[here].max(), 0.0))


def look(
    scene,
    pmap,
    footprint_r,
    table_bias,
    edge_margin=0.03,
    max_tilt_deg=3.0,
    z_tol=0.03,
    cell=0.01,
    band=0.05,
    inlier_tol=0.012,
    min_table_points=300,
    close_m=0.05,
    stride=1,
    whole=False,
    hand_deg=None,
    hand_tol_deg=HAND_TOL_DEG,
):
    """The pickable spots in one scene-camera frame (spots.Scene, `rgb` set; several, `fused`): the map's spots that
    plan with the table seen under the container's whole footprint plus `edge_margin` (`whole`: inside the table's
    outline, whole_table and table_by_colour's). What stands on the table is not checked
    (the user picks; the arm's collisions with the chair and its user are the map's and cuRobo's). A namespace:
    `problem` (why nothing can be picked, "" otherwise), `plane`, `tilt_deg`, `table_z` (the camera's table height,
    median over the pickable spots), `pick` (bool per map spot), `clear` (... with bare table seen under it and
    nothing on it: for a spot that isn't the user's own pick), `K`, `T`, `size`, `rgb`, `depth`, `stamp`.
    `hand_deg` (deg about vertical in arm_mount, 0 straight ahead, - to the arm's right; None: any): the fixed hand.
    Then `pick` keeps only spots planned with it whose footprint and approach corridor nothing stands in
    (`wrong_hand`, `beside`: the spots each took off)."""
    h_img, w_img = scene.depth_m.shape
    view = SimpleNamespace(
        problem="",
        plane=None,
        tilt_deg=None,
        table_z=None,
        pick=np.zeros(len(pmap.x), bool),
        clear=np.zeros(len(pmap.x), bool),
        wrong_hand=np.zeros(len(pmap.x), bool),
        beside=np.zeros(len(pmap.x), bool),
        K=scene.K,
        T=scene.T,
        size=(w_img, h_img),
        top=None,
        lit=None,
        rgb=getattr(scene, "rgb", None),  # the picture shown (the node's: the newest)
        seen=getattr(scene, "rgb", None),  # ... and the one this was measured on
        depth=scene.depth_m,
        stamp=scene.stamp,
    )
    pts = _cloud(scene.depth_m, scene.K, scene.T, stride)
    (x0, y0), (x1, y1) = pmap.bounds(pad=footprint_r + edge_margin + 0.1)
    in_box = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    expected = pmap.table_z - table_bias  # the table itself, where the map was planned
    near = in_box & (np.abs(pts[:, 2] - expected) < band)
    if np.count_nonzero(near) < min_table_points:
        view.problem = (
            f"the scene camera sees no table at the counter's height ({expected:.2f} m) where the arm places: "
            f"{np.count_nonzero(near)} depth points there"
        )
        return view
    plane = fit_plane(pts[near], 20.0, inlier_tol)
    if plane is None:
        view.problem = "no flat table surface in the scene camera's depth where the arm places"
        return view
    view.plane, view.tilt_deg = plane, spots.tilt_deg(plane)
    if view.tilt_deg > max_tilt_deg:
        view.problem = (
            f"the table looks {view.tilt_deg:.0f} degrees tilted to the scene camera, so the camera's calibration "
            "(its mount on the chair) is off and a spot from it would be too"
        )
        return view

    # the table seen, on a top-view grid over the map's area
    lo = np.array([x0, y0])
    shape = tuple(int(n) for n in np.ceil((np.array([x1, y1]) - lo) / cell).astype(int) + 1)
    p = pts[in_box]
    h = p[:, 2] - spots.plane_z(plane, p[:, 0], p[:, 1])
    tol = np.maximum(table_view.range_tol(np.linalg.norm(p - scene.T[:3, 3], axis=1)), inlier_tol)
    ij = np.floor((p[:, :2] - lo) / cell).astype(int)
    tbl = (ij >= 0).all(axis=1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1]) & (np.abs(h) < tol)
    if whole and view.rgb is not None:
        view.top = table_by_colour(view)
        if view.top is None:
            view.problem = "the table's top can't be told by its colour in the scene camera's picture"
            return view
        # a lap, a sleeve, a laptop by the table's edge is at the table's height too: only what has its colour is it
        uv, _ = spots.project(p, scene.K, scene.T)
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        tbl &= view.top[np.clip(v, 0, h_img - 1), np.clip(u, 0, w_img - 1)]
    seen = np.zeros(shape, bool)
    seen[ij[tbl, 0], ij[tbl, 1]] = True
    # the gaps between depth rows at grazing view (the counter from the chair is striped with them): closed up to
    # `close_m` across; a 5x5-cell closing left most of the counter seen as patches the footprint didn't fit in
    # disk closing and erosion by distance transforms (linear in the grid; a 12 cm disk's erosion was ~1800 ops a cell)
    grown = ndimage.distance_transform_edt(~seen) <= close_m / cell
    table = ndimage.distance_transform_edt(np.pad(grown, 1))[1:-1, 1:-1] > close_m / cell
    bare = ndimage.distance_transform_edt(np.pad(table | seen, 1))[1:-1, 1:-1] > footprint_r / cell
    if whole:
        table |= seen
        if view.top is not None:  # what of it the depth doesn't show: too near the camera, mostly
            gx, gy = (lo[a] + (np.arange(shape[a]) + 0.5) * cell for a in (0, 1))
            gx, gy = np.meshgrid(gx, gy, indexing="ij")
            z = spots.plane_z(plane, gx, gy)
            near = np.sqrt((gx - scene.T[0, 3]) ** 2 + (gy - scene.T[1, 3]) ** 2 + (z - scene.T[2, 3]) ** 2) < NEAR_M
            # ... its front face may look like its top: what is EDGE_M under it must be in the colour too
            table |= near & _in_image(view, gx, gy, z) & _in_image(view, gx, gy, z - EDGE_M)
        table = whole_table(table)
    table = ndimage.binary_fill_holes(table | seen)  # what stands on it, and its shadow, inside the table: table
    on = ndimage.distance_transform_edt(np.pad(table, 1))[1:-1, 1:-1] > (footprint_r + edge_margin) / cell
    si = np.floor((np.stack([pmap.x, pmap.y], 1) - lo) / cell).astype(int)
    inside = (si >= 0).all(axis=1) & (si[:, 0] < shape[0]) & (si[:, 1] < shape[1])
    pick = np.zeros(len(pmap.x), bool)
    k = np.flatnonzero(inside)
    pick[k] = pmap.ok[k] & on[si[k, 0], si[k, 1]]
    tall = (ij >= 0).all(axis=1) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1]) & (h > tol + 0.01) & (h < 0.5)
    stands = np.zeros(shape, bool)
    stands[ij[tall, 0], ij[tall, 1]] = True
    # the side check's (hand_deg): what rises at least STANDS_MIN_M over the table (the depth's noise at the table's
    # near edge, closest to the camera, reads 1-3 cm) and reaches down to it (within STANDS_ON_M: it stands on it,
    # not hovers like the arm)
    high = np.zeros(shape, bool)
    up = tall & (h > tol + STANDS_MIN_M)
    high[ij[up, 0], ij[up, 1]] = True
    low = np.zeros(shape, bool)
    reach = tall & (h < tol + STANDS_ON_M)
    low[ij[reach, 0], ij[reach, 1]] = True
    low = ndimage.binary_dilation(low, iterations=2)
    empty = ndimage.distance_transform_edt(~stands) > (footprint_r + cell) / cell if stands.any() else ~stands
    view.clear[k] = (bare & empty)[si[k, 0], si[k, 1]]
    if hand_deg is not None:
        view.wrong_hand = pmap.ok & ~hand_matches(pmap.hand, hand_deg, hand_tol_deg)
        # what stands on the table's top only: inside its outline (`table`), and standing up from it, not hovering
        on_top = ndimage.binary_dilation(high & low, iterations=1) & table
        # ... not nearer the camera than NEAR_M: its depth there is wrong (2026-12-11: an arc by the table's near
        # edge, under the image's bottom, read as standing and blocked most corridors back toward the arm)
        gx, gy = (lo[a] + (np.arange(shape[a]) + 0.5) * cell for a in (0, 1))
        gx, gy = np.meshgrid(gx, gy, indexing="ij")
        gz = spots.plane_z(plane, gx, gy)
        cam = scene.T[:3, 3]
        on_top &= np.sqrt((gx - cam[0]) ** 2 + (gy - cam[1]) ** 2 + (gz - cam[2]) ** 2) >= NEAR_M
        view.beside = pick & ~view.wrong_hand & blocked(pmap.x, pmap.y, hand_deg, footprint_r, on_top, lo, cell)
        n_on, n_hand = int(pick.sum()), int((pick & view.wrong_hand).sum())
        pick &= ~view.wrong_hand & ~view.beside
        if n_on and not pick.any():
            view.n_ok, view.n_on = int(pmap.ok.sum()), 0
            view.problem = (
                f"with the hand at its fixed {hand_deg:+.0f} degrees, no spot the camera sees on the table is in reach "
                f"and clear ({n_hand} need another angle, "
                f"{int(view.beside.sum())} have something beside them): drive the chair so the spot comes into range"
            )
            return view
    view.n_ok, view.n_on = int(pmap.ok.sum()), int(pick.sum())
    if not pick.any():
        view.problem = "the scene camera sees no part of the table where the arm can put the container down"
        return view
    view.table_z = float(np.median(spots.plane_z(plane, pmap.x[pick], pmap.y[pick])))
    off = view.table_z - expected
    if abs(off) > z_tol:
        view.problem = (
            f"the scene camera sees the table {abs(off) * 100:.0f} cm {'higher' if off > 0 else 'lower'} than the "
            f"counter the places were planned for ({expected:.2f} m): the chair or the camera's calibration has moved"
        )
        return view
    # each spot by itself too: across a table tilted within max_tilt_deg the height differs by centimetres
    view.pick = pick & (np.abs(spots.plane_z(plane, pmap.x, pmap.y) - expected) <= z_tol)
    return view


def hand_of(label) -> float:
    """A map spot's stored hand in degrees ("-30 deg", "-39 deg (straight out from the base)"), NaN if none."""
    try:
        return float(str(label).split()[0])
    except (IndexError, ValueError):
        return float("nan")


def hand_matches(labels, hand_deg, tol_deg=HAND_TOL_DEG):
    """Per map spot: its stored hand is within tol_deg of hand_deg."""
    a = np.array([hand_of(h) for h in np.asarray(labels).ravel()], float)
    d = np.abs((a - float(hand_deg) + 180.0) % 360.0 - 180.0)
    return np.isfinite(a) & (d <= tol_deg)


def blocked(x, y, hand_deg, footprint_r, stands, lo, cell, length=CORRIDOR_LENGTH_M, width=CORRIDOR_WIDTH_M):
    """Per spot (x, y, m in arm_mount): something stands (`stands`, the look's top-view grid from `lo` in `cell` m
    cells) in the container's footprint (`footprint_r`) or in the hand's approach corridor: the strip `length` back
    from the container's edge along the hand (`hand_deg`), `width` across."""
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    if not np.asarray(stands).any():
        return np.zeros(x.shape, bool)
    a = np.radians(float(hand_deg))
    ahead, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    step = cell / 2.0
    # the footprint's disk and the corridor behind it, as offsets from the spot (m)
    gx, gy = np.meshgrid(
        np.arange(-footprint_r, footprint_r + step, step), np.arange(-footprint_r, footprint_r + step, step)
    )
    disk = np.stack([gx.ravel(), gy.ravel()], 1)
    disk = disk[np.hypot(disk[:, 0], disk[:, 1]) <= footprint_r]
    u = np.arange(footprint_r, footprint_r + length + step / 2, step)
    v = np.arange(-width / 2.0, width / 2.0 + step / 2, step)
    uu, vv = np.meshgrid(u, v)
    strip = -uu.ravel()[:, None] * ahead + vv.ravel()[:, None] * across  # behind the spot: where the hand comes from
    offsets = np.concatenate([disk, strip])
    pts = np.stack([x, y], 1)[:, None, :] + offsets[None, :, :]
    ij = np.floor((pts - np.asarray(lo, float)) / cell).astype(int)
    inside = (ij[..., 0] >= 0) & (ij[..., 1] >= 0) & (ij[..., 0] < stands.shape[0]) & (ij[..., 1] < stands.shape[1])
    hit = np.zeros(ij.shape[:2], bool)
    hit[inside] = stands[ij[..., 0][inside], ij[..., 1][inside]]
    return hit.any(axis=1)


def whole_table(seen):
    """The whole table from the cells of it the camera saw: the convex outline of them, so what stands on it, its
    shadow and the ragged far edge take nothing off it. A table is convex. Patches of them under a 20th of the
    largest are strays."""
    label, n = ndimage.label(seen)
    if n == 0:
        return seen
    sizes = ndimage.sum(seen, label, np.arange(1, n + 1))
    patch = np.isin(label, 1 + np.flatnonzero(sizes >= 0.05 * sizes.max()))
    # without the few stray cells at its rim: they would stretch the outline
    solid = ndimage.binary_opening(patch, iterations=2)
    ij = np.argwhere(solid if solid.any() else patch)
    if len(ij) < 3 or np.ptp(ij, axis=0).min() == 0:
        return patch
    hull = Delaunay(ij[ConvexHull(ij).vertices])
    gi, gj = np.indices(seen.shape)
    return patch | (hull.find_simplex(np.stack([gi.ravel(), gj.ravel()], 1)) >= 0).reshape(seen.shape)


def table_by_colour(view, half=2):
    """HxW bool: the table's top in the picture, where the depth has holes too: the colour of what the depth shows to
    be table, joined to it. None without enough of it."""
    rgb, d = view.rgb[::half, ::half].astype(np.float32), view.depth[::half, ::half]
    v, u = np.mgrid[0 : view.depth.shape[0] : half, 0 : view.depth.shape[1] : half]
    _, _, s = _on_plane(view, u, v)
    with np.errstate(invalid="ignore", divide="ignore"):
        is_table = (d > 0) & (np.abs(d / s - 1.0) < 0.06) & (s < TOP_M)
        close = is_table & (s < 0.75)
    close = close if close.sum() >= 80 else is_table
    if close.sum() < 80:
        return None
    c = ndimage.gaussian_filter(rgb, (0.7, 0.7, 0))
    light, most = c.mean(-1), c.max(-1)
    colour = (most - c.min(-1)) / np.maximum(most, 1.0)
    with np.errstate(invalid="ignore"):
        like = (light > 0.80 * np.median(light[close])) & (colour < np.median(colour[close]) + 0.12) & (s < TOP_M)
    # over what stands on it, tape on it, shadows. By colour alone: a sleeve by its edge is at its height
    near = ndimage.binary_closing(np.pad(like, 8), np.ones((8, 8)))[8:-8, 8:-8] & np.isfinite(s)
    label, n = ndimage.label(ndimage.binary_opening(near, np.ones((2, 2))))
    on = label[is_table & like & (label > 0)]
    if not len(on):
        return None
    # every piece of it the things on it leave, where the depth shows table too
    count = np.bincount(on, minlength=n + 1)
    top = ndimage.binary_fill_holes(np.isin(label, np.flatnonzero(count >= max(20, 0.02 * count.max()))))
    return np.repeat(np.repeat(top, half, 0), half, 1)[: view.depth.shape[0], : view.depth.shape[1]]


def _in_image(view, x, y, z):
    """Whether points (grids, arm_mount) are seen inside view.top."""
    p = (np.stack([x, y, z], -1) - view.T[:3, 3]) @ view.T[:3, :3]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.round(view.K[0, 0] * p[..., 0] / p[..., 2] + view.K[0, 2])
        v = np.round(view.K[1, 1] * p[..., 1] / p[..., 2] + view.K[1, 2])
    h, w = view.top.shape
    ok = (p[..., 2] > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    out = np.zeros(ok.shape, bool)
    out[ok] = view.top[v[ok].astype(int), u[ok].astype(int)]
    return out


def _cloud(depth_m, K, T, stride=1, min_m=0.15, max_m=3.0):
    """spots.cloud's points (base frame) of every `stride`-th pixel each way: at 2, 7 mm apart at 1 m on the scene
    camera, still finer than the 1 cm grid, a quarter of the work."""
    d = np.asarray(depth_m, dtype=np.float32)[::stride, ::stride]
    v, u = np.nonzero((d > min_m) & (d < max_m))
    z = d[v, u].astype(float)
    u, v = u * stride, v * stride
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], axis=1) @ T[:3, :3].T + T[:3, 3]


def fit_plane(points, max_tilt_deg=20.0, tol=0.012, iters=96, sample=2000, seed=0):
    """spots.fit_plane's plane (z = a x + b y + c, the most points within `tol` among planes tilted at most
    `max_tilt_deg`, refined by least squares on its inliers), with every candidate scored at once on a sample:
    spots.fit_plane's one-candidate-at-a-time loop took 2.5 s a frame on the Orin. None if there is no such plane."""
    p = np.asarray(points, dtype=float)
    if len(p) < 3:
        return None
    rng = np.random.default_rng(seed)
    s = p[rng.choice(len(p), min(sample, len(p)), replace=False)]
    tri = s[rng.integers(0, len(s), (iters, 3))]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    good = np.abs(n[:, 2]) > 1e-9
    n, tri = n[good], tri[good]
    a, b = -n[:, 0] / n[:, 2], -n[:, 1] / n[:, 2]
    c = tri[:, 0, 2] - a * tri[:, 0, 0] - b * tri[:, 0, 1]
    level = np.hypot(a, b) <= np.tan(np.radians(max_tilt_deg))
    if not level.any():
        return None
    a, b, c = a[level], b[level], c[level]
    res = np.abs(s[None, :, 2] - (a[:, None] * s[None, :, 0] + b[:, None] * s[None, :, 1] + c[:, None]))
    k = int(np.argmax((res < tol).sum(axis=1)))
    plane = (a[k], b[k], c[k])
    for _ in range(2):  # least squares on the inliers among all the points
        inl = p[np.abs(p[:, 2] - spots.plane_z(plane, p[:, 0], p[:, 1])) < tol]
        if len(inl) < 3:
            return None
        A = np.c_[inl[:, 0], inl[:, 1], np.ones(len(inl))]
        plane = tuple(float(v) for v in np.linalg.lstsq(A, inl[:, 2], rcond=None)[0])
    if spots.tilt_deg(plane) > max_tilt_deg:
        return None
    return plane


def _rays(view, u, v):
    """Rays (N, 3) in arm_mount through pixels (u, v) of the scene camera, and its position."""
    K, T = view.K, view.T
    d = np.stack([(np.asarray(u, float) - K[0, 2]) / K[0, 0], (np.asarray(v, float) - K[1, 2]) / K[1, 1]], -1)
    d = np.concatenate([d, np.ones(d.shape[:-1] + (1,))], -1)
    return d @ T[:3, :3].T, T[:3, 3]


def _on_plane(view, u, v):
    """(x, y, range along the ray) where pixels (u, v) meet the table's plane; nan where they don't (above it)."""
    ray, eye = _rays(view, u, v)
    a, b, c = view.plane
    denom = ray[..., 2] - a * ray[..., 0] - b * ray[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (a * eye[0] + b * eye[1] + c - eye[2]) / denom
    s = np.where(s > 0, s, np.nan)
    return eye[0] + s * ray[..., 0], eye[1] + s * ray[..., 1], s


def _nearest_pick(pmap, view, x, y):
    """Index of the pickable map spot at (x, y)'s grid cell per point (-1 where there is none), and its distance."""
    k = pmap.at(x, y)
    k = np.where((k >= 0) & view.pick[np.maximum(k, 0)], k, -1)
    dist = np.where(
        k >= 0, np.hypot(np.asarray(x) - pmap.x[np.maximum(k, 0)], np.asarray(y) - pmap.y[np.maximum(k, 0)]), np.inf
    )
    return k, dist


def pickable_pixels(pmap, view, window=None):
    """HxW bool (or the `window` (u0, v0, u1, v1) of it, integer pixels): the camera's pixels showing table where a
    pickable spot is (within 0.75 grid step), but for what stands on it or in front of it."""
    w, h = view.size
    u0, v0, u1, v1 = window if window is not None else (0, 0, w, h)
    v, u = np.mgrid[v0:v1, u0:u1]
    x, y, s = _on_plane(view, u, v)
    k, dist = _nearest_pick(pmap, view, x, y)
    hit = (k >= 0) & (dist <= pmap.step * 0.75)
    # what the camera sees there is the table (or no depth), not something over it. Its height, not its range, tells:
    # at a grazing view 3 cm of depth noise in height is 10 cm of range, and the table came out striped
    ray, eye = _rays(view, u, v)
    d = view.depth[v0:v1, u0:u1]
    p = eye + d[..., None] * ray
    over = p[..., 2] - spots.plane_z(view.plane, p[..., 0], p[..., 1])
    shown = (d <= 0) | (over < STANDS_M)
    if view.top is not None:  # too near the camera its depth is wrong: the table by its colour
        shown |= view.top[v0:v1, u0:u1] & (s < NEAR_M)
    return hit & shown


def crop_box(pmap, view, footprint_r, aspect=OUT_SIZE[0] / OUT_SIZE[1], pad=0.6):
    """(u0, v0, u1, v1) of the camera image: the map's planned area on the table (its corners projected), padded,
    widened to `aspect`, clipped to the image."""
    sel = view.pick if view.pick.any() else pmap.ok
    xs, ys = pmap.x[sel], pmap.y[sel]
    r = footprint_r
    corners = np.array(
        [
            [x, y, float(spots.plane_z(view.plane, x, y))]
            for x in (xs.min() - r, xs.max() + r)
            for y in (ys.min() - r, ys.max() + r)
        ]
    )
    uv, z = spots.project(corners, view.K, view.T)
    uv = uv[z > 0.05]
    w, h = view.size
    if not len(uv):
        return 0.0, 0.0, float(w), float(h)
    u0, v0 = uv.min(axis=0)
    u1, v1 = uv.max(axis=0)
    du, dv = (u1 - u0) * 0.08 + 10, (v1 - v0) * pad + 10
    u0, u1, v0, v1 = u0 - du, u1 + du, v0 - dv, v1 + dv
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    bw = max(u1 - u0, (v1 - v0) * aspect)
    bh = bw / aspect
    bw, bh = min(bw, w), min(bh, h)
    if bw / bh > aspect:
        bw = bh * aspect
    else:
        bh = bw / aspect
    u0 = float(np.clip(cu - bw / 2, 0, w - bw))
    v0 = float(np.clip(cv - bh / 2, 0, h - bh))
    return u0, v0, u0 + bw, v0 + bh


def _resample(image, box, size):
    """`image` (HxWx3) cut to box (u0, v0, u1, v1) and resized to size (w, h), bilinear."""
    u0, v0, u1, v1 = box
    w, h = size
    H, W = image.shape[:2]
    us = np.clip(u0 + (np.arange(w) + 0.5) * (u1 - u0) / w - 0.5, 0, W - 1)
    vs = np.clip(v0 + (np.arange(h) + 0.5) * (v1 - v0) / h - 0.5, 0, H - 1)
    a, b = np.floor(us).astype(int), np.floor(vs).astype(int)
    a1, b1 = np.minimum(a + 1, W - 1), np.minimum(b + 1, H - 1)
    fu, fv = (us - a).astype(np.float32)[None, :, None], (vs - b).astype(np.float32)[:, None, None]
    rows = image[np.r_[b, b1]].astype(np.float32)  # the two rows each output row reads, once
    top, bot = rows[:h], rows[h:]
    top = top[:, a] * (1 - fu) + top[:, a1] * fu
    bot = bot[:, a] * (1 - fu) + bot[:, a1] * fu
    return (top * (1 - fv) + bot * fv).astype(np.uint8)


def _nearest(mask, box, size):
    """A bool image cut to box and resized to size, nearest pixel."""
    u0, v0, u1, v1 = box
    w, h = size
    H, W = mask.shape
    us = np.clip(np.floor(u0 + (np.arange(w) + 0.5) * (u1 - u0) / w).astype(int), 0, W - 1)
    vs = np.clip(np.floor(v0 + (np.arange(h) + 0.5) * (v1 - v0) / h).astype(int), 0, H - 1)
    return mask[vs[:, None], us[None, :]]


def render(pmap, view, box, footprint_r, ring=None, ring_ok=True, size=OUT_SIZE):
    """The overlay picture: the camera's image cut to `box` and scaled to `size`, the pickable table in full colour
    with a white outline, everything else dimmed and grey; with `ring` (x, y) the container's outline there (yellow,
    or red with a cross if not `ring_ok`)."""
    rgb = view.rgb if view.rgb is not None else np.full(view.depth.shape + (3,), 128, np.uint8)
    # only the box's pixels: the picture shows nothing else
    H, W = view.depth.shape
    u0, v0 = max(int(np.floor(box[0])), 0), max(int(np.floor(box[1])), 0)
    u1, v1 = min(int(np.ceil(box[2])) + 1, W), min(int(np.ceil(box[3])) + 1, H)
    local = (box[0] - u0, box[1] - v0, box[2] - u0, box[3] - v0)
    out = rgb[v0:v1, u0:u1].astype(np.float32)
    grey = out.mean(axis=-1, keepdims=True) * DIM
    if view.plane is not None and view.pick.any():
        window = (u0, v0, u1, v1)
        if view.lit is None or view.lit[0] != window:  # the same on every picture of a held view
            view.lit = window, ndimage.binary_opening(pickable_pixels(pmap, view, window=window), iterations=1)
        mask = view.lit[1]
    else:
        mask = np.zeros(out.shape[:2], bool)
    out = np.where(mask[..., None], out, grey)
    image = _resample(out.clip(0, 255).astype(np.uint8), local, size)
    # the outline, drawn at the output's resolution so it stays thin
    m = _nearest(mask, local, size)
    edge = m & ~ndimage.binary_erosion(m, iterations=2)
    image[edge] = OUTLINE
    if ring is not None and view.plane is not None:
        _draw_ring(image, view, box, size, ring, footprint_r, RING_OK if ring_ok else RING_BAD, cross=not ring_ok)
    return image


def _to_out(view, box, size, pts):
    uv, z = spots.project(pts, view.K, view.T)
    u0, v0, u1, v1 = box
    return np.stack([(uv[:, 0] - u0) * size[0] / (u1 - u0), (uv[:, 1] - v0) * size[1] / (v1 - v0)], 1), z


def _draw_ring(image, view, box, size, xy, radius, colour, cross=False, width=5):
    x, y = xy
    z = float(spots.plane_z(view.plane, x, y)) + 0.003
    a = np.linspace(0, 2 * np.pi, 1440)
    pts = np.stack([x + radius * np.cos(a), y + radius * np.sin(a), np.full_like(a, z)], 1)
    uv, depth = _to_out(view, box, size, pts)
    uv = uv[depth > 0.05]
    h, w = image.shape[:2]
    inside = np.zeros((h, w), bool)
    if len(uv) > 2:  # filled, translucent: the output pixels whose ray meets the table inside the circle
        u_lo, v_lo = np.floor(uv.min(axis=0)).astype(int)
        u_hi, v_hi = np.ceil(uv.max(axis=0)).astype(int)
        u_lo, v_lo, u_hi, v_hi = max(u_lo, 0), max(v_lo, 0), min(u_hi, w - 1), min(v_hi, h - 1)
        if u_hi > u_lo and v_hi > v_lo:
            pv, pu = np.mgrid[v_lo : v_hi + 1, u_lo : u_hi + 1]
            b0, b1, b2, b3 = box
            cu_ = b0 + (pu + 0.5) * (b2 - b0) / size[0] - 0.5
            cv_ = b1 + (pv + 0.5) * (b3 - b1) / size[1] - 0.5
            px, py, _ = _on_plane(view, cu_, cv_)
            inside[v_lo : v_hi + 1, u_lo : u_hi + 1] = np.nan_to_num(np.hypot(px - x, py - y), nan=np.inf) <= radius
    image[inside] = (image[inside] * 0.6 + colour * 0.4).astype(np.uint8)
    for du in range(-(width // 2), width // 2 + 1):
        for dv in range(-(width // 2), width // 2 + 1):
            u = np.round(uv[:, 0]).astype(int) + du
            v = np.round(uv[:, 1]).astype(int) + dv
            m = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            image[v[m], u[m]] = colour
    (c,), _ = _to_out(view, box, size, np.array([[x, y, z]]))
    cu, cv = int(round(c[0])), int(round(c[1]))
    n = 14 if cross else 4
    for t in range(-n, n + 1):
        for dd in range(-2, 3):
            for a_, b_ in (
                ((cu + t, cv + t + dd), (cu + t, cv - t + dd)) if cross else ((cu + t, cv + dd), (cu + dd, cv + t))
            ):
                if 0 <= a_ < w and 0 <= b_ < h:
                    image[b_, a_] = colour


def tap_xy(view, box, event, size=OUT_SIZE):
    """(x, y) on the table's plane under a tap (RunUI.ask's on_image_tap event) on the overlay picture or the scene
    camera's own image; (None, why) when it isn't on the table."""
    try:
        tu, tv = (float(c) for c in event["tap_point"])
        wi, hi = (float(c) for c in event["image_size"])
    except (KeyError, TypeError, ValueError):
        return None, "the tap came without a point on the picture"
    stream = event.get("stream_id", OVERLAY_STREAM)
    if stream == OVERLAY_STREAM:
        u0, v0, u1, v1 = box
        u, v = u0 + tu / wi * (u1 - u0), v0 + tv / hi * (v1 - v0)
    elif stream == SCENE_STREAM:
        u, v = tu / wi * view.size[0], tv / hi * view.size[1]
    else:
        return None, f"a tap on {stream!r}, which the picker doesn't read: tap the table's picture"
    x, y, s = _on_plane(view, np.array([u]), np.array([v]))
    if not np.isfinite(s[0]):
        return None, "that tap isn't on the table"
    return (float(x[0]), float(y[0])), ""


def tapped(pmap, view, box, event, snap=None, size=OUT_SIZE):
    """(index of the map spot under a tap, "") -- the pickable spot nearest where it meets the table, within `snap`
    (default 1.5 grid steps) -- or (None, why) for the user."""
    xy, why = tap_xy(view, box, event, size)
    if xy is None:
        return None, why
    x, y = xy
    snap = 1.5 * pmap.step if snap is None else snap
    # the grid cells round the tap (the lookup table), the nearest pickable one within snap
    i0, j0 = pmap.cell(x, y)
    r = int(np.ceil(snap / pmap.step))
    best, best_d = None, np.inf
    for i in range(i0 - r, i0 + r + 1):
        for j in range(j0 - r, j0 + r + 1):
            if 0 <= i < pmap.grid.shape[0] and 0 <= j < pmap.grid.shape[1]:
                k = int(pmap.grid[i, j])
                if k >= 0 and view.pick[k]:
                    d = float(np.hypot(pmap.x[k] - x, pmap.y[k] - y))
                    if d <= snap and d < best_d:
                        best, best_d = k, d
    if best is not None:
        return best, ""
    j = int(pmap.at(x, y))
    if j < 0:
        return None, "the arm can't reach there"
    if not pmap.ok[j]:
        return None, "the arm can't put the container down there"
    if getattr(view, "wrong_hand", None) is not None and view.wrong_hand[j]:
        return None, "the hand can't come in at its fixed angle there: drive the chair so the spot comes into range"
    if getattr(view, "beside", None) is not None and view.beside[j]:
        return None, "something stands there or beside it, in the hand's way"
    return None, "that's too near the table's edge"
