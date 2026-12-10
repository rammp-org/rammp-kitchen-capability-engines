"""A grab's recovery at the pre-look (Alex 12-09: "if it fails we need to account for it the best
and allow a smart way through that costs the least time as possible"): what the pipeline does by
itself after a refusal or a failure, before it holds with Retry / Adjust / Back out.

    kind_of    the failure's branch from its failures.Reason (its check) and whether it moved:
                 LOOK     the item off where the scan put it, or not seen (the strategy's own look:
                          the can's, the cup's handle, the container's brim)
                 DRIVE    no pre-grasp or no way in from where the chair is
                 REGRASP  the gripper closed on nothing (it reopened and its path was reversed)
    decide     one wrist look (the scan's SAM 3 detect) at where the item should be: RETARGET the
               one candidate of its class there (the only one within RADIUS_M, or the only one
               within the grab's refine tolerance; a cup taken by its handle: the candidates with
               a blue handle beside them first, handle_label.py), PICK when several are, NONE when
               none is. A candidate on another scanned item is that item, never this one.
    views      when the item is not seen, or seen where expected while the strategy's own look
               failed: the wrist camera moved to a better view of where it should be. Candidate
               camera poses round the pre-look's (aimed at the item; left, right, up, down, back,
               ...) ranked by expected visibility (visibility: the item's points inside the image,
               the sight lines not through the shelf over it, the shelf under it, the fridge's side
               walls or another item's box, and not at a grazing angle to the fridge's front); the
               best are path-checked while the arm moves out (pipeline), so the move is instant.
    drive      the chair's drive nearest 0 (forward first, then back, DRIVE_STEP_M steps within
               approach.chair_room's room) that makes the strategy's pre-grasp feasible.
    Tally      what one grab spent: each automatic recovery runs at most once per grab (take), so
               nothing loops; its extra moves, looks and drives are counted for the result.

The bounded steps of every branch (extra arm moves, wrist looks, chair drives; the grasp's own
moves not counted):
    LOOK -> RETARGET          0 moves, 1 look, then the grasp again
    LOOK -> VIEW -> RETARGET  1 move (the view), 2 looks, the grasp from the view
    LOOK -> VIEW -> NONE      2 moves (the view and back), 2 looks, then the hold
    LOOK -> PICK              0 moves (1 with a view), 1 look (2), the user's tap, the grasp
    DRIVE                     0 moves, 1 chair drive (the drive-in's fences), the grasp again
    REGRASP                   0 moves (its path was reversed by the failure), 1 look, 1 grasp
    the move out              its route variants planned and checked before Grab (routes)

Pure: numpy. No ROS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from .items import to_front
from .obstacles import front_axes

# branches
LOOK, VIEW, PICK, DRIVE, REGRASP = "look", "view", "pick", "drive", "regrasp"
# a look's decisions
RETARGET, NONE = "retarget", "none"

LOOK_CHECKS = ("scan_mismatch", "not_seen")  # failures.explain's checks a look answers
# ... a drive may answer: geometric refusals go to the drive (reviewer 12-09), never a re-look
REACH_CHECKS = ("reach", "plan", "back_wall")
MISS_CHECKS = ("empty_grip",)  # ... a second grasp answers

RADIUS_M = 0.20  # a found item of the class this near where the scan put it may be it (12-09: 13.9)
MOVED_MIN_M = 0.02  # found this near the scan's: it did not move (a better view, not a retarget)
OTHER_M = 0.06  # found this near another scanned item: that item (shelf_view's match_m)

# the view candidates round the pre-look's camera, in the front's axes (out of the fridge, to the
# robot's left, up), each aimed at where the item should be
VIEW_OFFSETS = (
    ("aimed", 0.0, 0.0, 0.0),
    ("left", 0.0, 0.08, 0.0),
    ("right", 0.0, -0.08, 0.0),
    ("up", 0.0, 0.0, 0.06),
    ("down", 0.0, 0.0, -0.06),
    ("back", 0.14, 0.0, 0.0),
    ("up-left", 0.0, 0.08, 0.06),
    ("up-right", 0.0, -0.08, 0.06),
    ("back-up", 0.14, 0.0, 0.06),
)
VIEW_SAME_M, VIEW_SAME_DEG = 0.01, 3.0  # a candidate this near the pre-look's camera: the same view
VIEW_MIN_SCORE = 0.5  # a view expected to see less: not worth the move
VIEW_KEEP = 3  # the best this many are path-checked while the arm moves out
FRAME_MARGIN = 0.06  # an item's point this near the image's edge (fraction): not in the frame
GRAZE_MAX_DEG = 60.0  # the sight line this far off the fridge's normal: grazing, no view
NEAR_M = 0.12  # the camera nearer the item than this: under the depth's range, no view
SIGHT_CLEAR_M = 0.005  # a sight line this near a shelf's or a wall's face: blocked
# the wrist camera's field of view when no intrinsics are known (D405 colour: 87 x 58 deg)
FOV_DEG = (87.0, 58.0)
IMAGE_WH = (640, 400)

DRIVE_STEP_M = 0.05  # the drive search's step (cup_grab.chair_stop's)
DRIVE_BACK_MAX_M = 0.10  # at most this far back
DRIVE_PROBES = 6  # at most this many feasibility checks (0 first)


def kind_of(reason, failed: bool) -> str | None:
    """The automatic recovery for `reason` (failures.Reason), or None (the hold at once)."""
    if reason.check in MISS_CHECKS and failed:
        return REGRASP
    if reason.check in LOOK_CHECKS:
        return LOOK
    if reason.check in REACH_CHECKS:
        return DRIVE
    return None


@dataclass
class Tally:
    """One grab's recoveries: `used` the branches taken (each at most once: take), the extra arm
    moves, wrist looks and chair drives they cost, and each decision ((branch, what, line))."""

    used: set = field(default_factory=set)
    moves: int = 0
    looks: int = 0
    drives: int = 0
    decisions: list = field(default_factory=list)

    def take(self, branch: str) -> bool:
        """True the first time `branch` is asked for in this grab, False after."""
        if branch in self.used:
            return False
        self.used.add(branch)
        return True

    def note(self, branch: str, what: str, line: str) -> None:
        self.decisions.append((branch, what, line))

    def to_dict(self) -> dict:
        return {
            "used": sorted(self.used),
            "moves": self.moves,
            "looks": self.looks,
            "drives": self.drives,
            "decisions": [list(d) for d in self.decisions],
        }


# ------------------------------------------------------------------ the look's decision


@dataclass
class Decision:
    """A look's answer: RETARGET `item` (the candidate as this item: its id, class and handle),
    PICK among `candidates` (nearest first), or NONE. `moved_m`: the retarget's distance from where
    the scan put it."""

    kind: str
    item: object = None
    candidates: tuple = ()
    moved_m: float = 0.0
    why: str = ""


def _dist(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a.center, dtype=float) - np.asarray(b.center, float)))


def candidates(item, found, others=(), radius_m: float = RADIUS_M, other_m: float = OTHER_M):
    """The found items that may be `item`, nearest the scan's place first: its class (or a
    shelf_grab.SYNONYMS name for it) within radius_m, not within other_m of another scanned item
    (`others`, as the arm sees them now) nearer to it than to the expected spot."""
    from .shelf_grab import same_class

    out = []
    for f in found or ():
        if not same_class(f.cls, item.cls):
            continue
        d = _dist(f, item)
        if d > radius_m:
            continue
        mine = True
        for o in others:
            if o.item_id == item.item_id:
                continue
            d_o = _dist(f, o)
            if d_o <= other_m and d_o < d:
                mine = False
                break
        if mine:
            out.append(f)
    out.sort(key=lambda f: _dist(f, item))
    return out


def as_item(item, got):
    """`got` (a found item) as `item`: its id, class and handle kept (its route with them)."""
    return replace(got, item_id=item.item_id, cls=item.cls, handle=getattr(item, "handle", False))


def decide(item, found, others=(), tol_m: float = 0.05, handle_first: bool = False) -> Decision:
    """The look's decision (module docstring). `tol_m`: the grab's refine tolerance
    (grab_refine_tol_m); `handle_first`: the item is the drinking cup: candidates with a blue
    handle beside them (Item.handle) first, the rest only when none has one."""
    cands = candidates(item, found, others)
    if handle_first:
        marked = [c for c in cands if getattr(c, "handle", False)]
        cands = marked or cands
    if not cands:
        seen = ", ".join(sorted({f.cls for f in found or ()})) or "nothing"
        return Decision(NONE, why=f"no {item.cls} within {RADIUS_M * 100:.0f} cm (saw {seen})")
    near = [c for c in cands if _dist(c, item) <= tol_m]
    if len(near) == 1 or len(cands) == 1:
        got = near[0] if len(near) == 1 else cands[0]
        d = _dist(got, item)
        return Decision(RETARGET, as_item(item, got), tuple(cands), d,
                        f"one {item.cls} {d * 100:.1f} cm from the scan's")  # fmt: skip
    return Decision(PICK, None, tuple(cands), 0.0,
                    f"{len(cands)} {item.cls}s within {RADIUS_M * 100:.0f} cm")  # fmt: skip


def left_to_right(front, items) -> list:
    """`items` as the user sees them from the chair: the robot's left (the front's +a) first."""
    return sorted(items, key=lambda i: -float(to_front(front, np.asarray(i.center, float))[1]))


# ------------------------------------------------------------------ views


def _K(K, wh):
    if K is not None:
        return np.asarray(K, dtype=float), tuple(wh or IMAGE_WH)
    w, h = IMAGE_WH
    fx = (w / 2.0) / math.tan(math.radians(FOV_DEG[0]) / 2.0)
    fy = (h / 2.0) / math.tan(math.radians(FOV_DEG[1]) / 2.0)
    return np.array([[fx, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]]), (w, h)


def sample_points(item, front) -> np.ndarray:
    """Where on the item a view must see (S): its centre, its face toward the arm, its left and
    right sides and its top and bottom, a little inside its box."""
    n, a, up = front_axes(front)
    c = np.asarray(item.center, dtype=float)
    dn, da, dz = (0.4 * float(s) for s in item.size)
    return np.array([c, c - n * dn, c + a * da, c - a * da, c + up * dz, c - up * dz])


def _box_hit(p0, p1, lo, hi) -> bool:
    """The segment p0-p1 (front coordinates) passes through the box [lo, hi] (slab test), its
    ends left out (the item's own points sit inside its box)."""
    d = p1 - p0
    t0, t1 = 0.02, 0.98
    for k in range(3):
        if abs(d[k]) < 1e-12:
            if p0[k] < lo[k] or p0[k] > hi[k]:
                return False
            continue
        a, b = (lo[k] - p0[k]) / d[k], (hi[k] - p0[k]) / d[k]
        a, b = min(a, b), max(a, b)
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return False
    return True


def sight(item, front, cam_p, pt, above=None, thick=0.02, wall=0.0, others=()) -> str:
    """'' when the line from the camera at cam_p to the item's point pt (S) is clear inside the
    fridge, else what it passes through: the shelf over the item (its bottom at `above` - thick,
    front height), the shelf under it (its top at item.bottom), the fridge's side walls (`wall`
    thick) or another item's box (`others`)."""
    c = to_front(front, np.asarray(cam_p, dtype=float))
    t = to_front(front, np.asarray(pt, dtype=float))
    # the line's part inside the fridge: from the front plane (or the camera, inside) to the point
    d0 = max(0.0, float(c[0]))
    if t[0] > d0 and t[0] - c[0] > 1e-9:
        s0 = (d0 - c[0]) / (t[0] - c[0])
        q0 = c + s0 * (t - c)
        hs = (float(q0[2]), float(t[2]))
        lats = (float(q0[1]), float(t[1]))
        if above is not None and max(hs) > float(above) - float(thick) - SIGHT_CLEAR_M:
            return "the shelf over it"
        if min(hs) < float(item.bottom) - SIGHT_CLEAR_M:
            return "the shelf under it"
        half = float(front["width"]) / 2.0 - float(wall) - SIGHT_CLEAR_M
        if max(abs(v) for v in lats) > half:
            return "the fridge's side wall"
    for o in others:
        if o.item_id == item.item_id:
            continue
        oc = to_front(front, np.asarray(o.center, dtype=float))
        half = 0.5 * np.asarray(o.size, dtype=float)
        if _box_hit(c, t, oc - half, oc + half):
            return f"{o.item_id}"
    return ""


def visibility(item, front, T_S_cam, K=None, wh=None, above=None, thick=0.02, wall=0.0,
               others=()) -> tuple:  # fmt: skip
    """(score 0..1, why): how much of the item a camera at T_S_cam (optical frame, S) is expected
    to see: the fraction of its sample points in the image (FRAME_MARGIN off its edges) with a
    clear sight line, times the cosine of the sight line's angle off the fridge's normal; 0 when
    that angle is past GRAZE_MAX_DEG or the item is nearer than NEAR_M. `why` the first thing that
    cuts it, '' when nothing does."""
    T = np.asarray(T_S_cam, dtype=float)
    K, (w, h) = _K(K, wh)
    p = T[:3, 3]
    n, _, _ = front_axes(front)
    c = np.asarray(item.center, dtype=float)
    ray = c - p
    dist = float(np.linalg.norm(ray))
    if dist < NEAR_M:
        return 0.0, f"{dist * 100:.0f} cm from the item (under {NEAR_M * 100:.0f})"
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(ray @ n) / dist))))
    if ang > GRAZE_MAX_DEG:
        return 0.0, f"{ang:.0f} deg off the fridge's normal (grazing)"
    pts = sample_points(item, front)
    seen, why = 0, ""
    for pt in pts:
        P = T[:3, :3].T @ (pt - p)
        if P[2] <= 0.02:
            why = why or "behind the camera"
            continue
        u, v = (K @ P)[:2] / P[2]
        mu, mv = FRAME_MARGIN * w, FRAME_MARGIN * h
        if not (mu <= u <= w - mu and mv <= v <= h - mv):
            why = why or "out of the frame"
            continue
        blocked = sight(item, front, p, pt, above, thick, wall, others)
        if blocked:
            why = why or f"through {blocked}"
            continue
        seen += 1
    return seen / len(pts) * math.cos(math.radians(ang)), why


@dataclass
class View:
    """A view candidate: `name`, the camera's pose (S), its expected visibility and why not 1."""

    name: str
    T_S_cam: np.ndarray
    score: float
    why: str = ""


def turned_to(R0, target_dir) -> np.ndarray:
    """R0 turned by the least rotation that takes its z (the optical axis) onto target_dir: the
    camera aimed with its roll about the axis kept (no wrist spin for an upright image)."""
    z0 = np.asarray(R0, dtype=float)[:, 2]
    z1 = np.asarray(target_dir, dtype=float)
    z1 = z1 / np.linalg.norm(z1)
    axis = np.cross(z0, z1)
    s, c = float(np.linalg.norm(axis)), float(z0 @ z1)
    if s < 1e-9:
        return np.asarray(R0, dtype=float).copy()
    k = axis / s
    Kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    ang = math.atan2(s, c)
    R = np.eye(3) + math.sin(ang) * Kx + (1.0 - math.cos(ang)) * (Kx @ Kx)
    return R @ np.asarray(R0, dtype=float)


def view_poses(item, front, T_S_cam0) -> list:
    """[(name, T_S_cam)]: VIEW_OFFSETS from the camera at T_S_cam0, each aimed at the item's
    centre with the camera's roll kept (turned_to); the pre-look's own view left out."""
    n, a, up = front_axes(front)
    T0 = np.asarray(T_S_cam0, dtype=float)
    p0 = T0[:3, 3]
    c = np.asarray(item.center, dtype=float)
    out = []
    for name, back, left, upm in VIEW_OFFSETS:
        p = p0 - back * n + left * a + upm * up
        if float(np.linalg.norm(c - p)) < 1e-6:
            continue
        R = turned_to(T0[:3, :3], c - p)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        dp = float(np.linalg.norm(p - p0))
        dr = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R.T @ T0[:3, :3]) - 1.0) / 2.0))))
        if dp < VIEW_SAME_M and dr < VIEW_SAME_DEG:
            continue
        out.append((name, T))
    return out


def rank_views(item, front, T_S_cam0, K=None, wh=None, above=None, thick=0.02, wall=0.0,
               others=()) -> tuple:  # fmt: skip
    """(the views worth a move, best first: score at least VIEW_MIN_SCORE, the smaller move first
    among equal scores; the pre-look's own View)."""
    here = View("pre-look", np.asarray(T_S_cam0, dtype=float),
                *visibility(item, front, T_S_cam0, K, wh, above, thick, wall, others))  # fmt: skip
    views = []
    p0 = np.asarray(T_S_cam0, dtype=float)[:3, 3]
    for name, T in view_poses(item, front, T_S_cam0):
        s, why = visibility(item, front, T, K, wh, above, thick, wall, others)
        if s >= VIEW_MIN_SCORE:
            views.append(View(name, T, s, why))
    views.sort(key=lambda v: (-round(v.score, 2), float(np.linalg.norm(v.T_S_cam[:3, 3] - p0))))
    return views, here


# ------------------------------------------------------------------ the chair's drive


def drive_search(feasible, room_m: float, back_m: float = DRIVE_BACK_MAX_M,
                 step: float = DRIVE_STEP_M, probes: int = DRIVE_PROBES,
                 checkpoint=lambda: None) -> tuple:  # fmt: skip
    """(b, why, tried): the chair's drive b (m, + forward toward the fridge) nearest 0 at which
    feasible(b) -> (ok, why) is ok: 0 first (ok there: (0.0, ...): the model sees no drive that
    helps), then +step, -step, +2 step, ... forward within room_m (approach.chair_room's), back
    within back_m, at most `probes` checks. (None, the first why, tried) when none is ok."""
    order = [0.0]
    k = 1
    while len(order) < probes and (k * step <= room_m + 1e-9 or k * step <= back_m + 1e-9):
        if k * step <= room_m + 1e-9:
            order.append(k * step)
        if len(order) < probes and k * step <= back_m + 1e-9:
            order.append(-k * step)
        k += 1
    tried, first = [], ""
    for b in order[:probes]:
        checkpoint()
        ok, why = feasible(b)
        tried.append((round(b, 3), bool(ok), why))
        if ok:
            return b, why, tried
        first = first or why
    return None, first, tried


# ------------------------------------------------------------------ what the user reads


def line(kind: str, cls: str, **kw) -> str:
    """The one plain line for the feed: what happened and what the robot does about it."""
    if kind == RETARGET:
        return f"the {cls} is {kw['cm']:.0f} cm from where the scan saw it: grabbing it there"
    if kind == VIEW:
        return f"the {cls} isn't seen well from here: looking from {kw['name']}"
    if kind == PICK:
        return f"{kw['n']} {cls}s near where the scan saw it: tap the one to grab"
    if kind == DRIVE:
        way = "closer" if kw["b"] > 0 else "back"
        return (
            f"can't reach the {cls} from here: drive {abs(kw['b']) * 100:.0f} cm {way}; the grab "
            "goes on by itself"
        )
    if kind == REGRASP:
        return f"the gripper closed on nothing: looking again and grabbing the {cls} once more"
    raise ValueError(f"no line for {kind!r}")
