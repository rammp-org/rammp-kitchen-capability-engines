"""Close the fridge: push the open door most of the way shut with the hand, which may hold a container -- no grasp.

The motion -- holding the container, every leg holds the hand's tilt (HOLD_LEVEL: it never tips it; turning about
vertical is free); with an empty hand the route may tilt it (cuRobo found no level route to most push starts, 11-10
sim):
1. To a push start (a free leg, cuRobo's route): behind the door -- round the hinge past the open door (where the door
   file says it is: the push-open leaves it at PUSH_OPEN_TO_DEG), clear of it there by CLOSE_START_GAP_M -- at a
   distance from the hinge out near the free edge (CLOSE_RADII_FROM_EDGE_M, furthest first: leverage), at a height
   within the door, the hand as it is now or turned about vertical. cuRobo's world has the door, its handle, the
   cabinet and the chair; the container -- a sphere carried with the hand (CONTAINER_M, CONTAINER_CENTRE_TOOL_M), which
   cuRobo doesn't see -- is checked along its route here. The fridge is never shifted to stand in for it. Only if no
   route plans is it given the old one: back in front of the door's free edge, then sideways.
2. The push: ONE leg (local IK, a pose every CLOSE_POINT_DEG) round the hinge at that distance toward shut, until the
   hand's real box (HAND_BOX_TOOL_M) or the container -- whichever touches first, at any angle, the handle included --
   would have the door at `close_to_deg`: it swings shut by itself from there. Any part may push: the hand's box or
   the container. Checked against the cabinet only: it pushes the door. Only this is scripted: it is contact, which
   cuRobo can't plan.
3. Back straight out up to `retreat_dist` (the door, now further shut, in the world).
One trajectory, stopping at the end of the push.

Two strategies, picked by the gripper at the close's start (gripper_holds: closed past CLOSE_HOLDING_GRIPPER) and by
nothing else. Holding the container: the flick -- the Nov 5 holding close (2064876) on this planner: the push leg runs
at CLOSE_FLICK_SCALE of its full speed (x speed / CLOSE_SPEED), not the contact cap, so the door let go at
`close_to_deg` coasts shut, as it did on the arm. With an empty hand: the push, at the contact cap, as it was. The
route, the push's path, the back-out, the wheelchair move and the checks are the same for both; only the push leg's
timing differs. The door is planned where the open saved it, shifted by the
wheelchair's move. The push starts are tried furthest from the hinge first, then by height (nearest the hand), then by
hand turn; at most CLOSE_TRIES of those whose geometry works are planned by cuRobo per wheelchair move.

Before that, the wheelchair is moved straight back or forward by the smallest of CLOSE_CHAIR_MOVES_M whose plan passes
(or by the goal's chair_back); the arm, held, must clear the door all through the move (the route to the push start is
planned from where it is against the door at CHAIR_MOVE_STEPS points along the move). A plan saves its move in the
door file, and an execute goal with chair_moved uses it; with the goal's `drive_base` the base drives it instead and
the close is planned again against the door shifted by the move the base really made.
"""

import collections
import contextlib
import itertools
import multiprocessing
import signal
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from fridge_hook._door import common as dc
from fridge_hook._door import open_door as shared
from fridge_hook._door.common import Refused, save_door_geometry, say

from . import constants as F
from . import planning as pl
from . import relocalize
from .motion import load_door, logged_run, opened, shifted_by
from .world import HANDLE_MOUNTS_M, HANDLE_PROTRUSION_M, HANDLE_WIDTH_M, FridgeModel

# The goal's settings, and their defaults: F.CLOSE_SETTINGS holds what a close of this fridge doesn't vary.
GOAL_SETTINGS = {
    "door_deg": None,  # how far the door is open now (deg); None: the door file's
    "retreat_dist": F.CLOSE_SETTINGS["retreat_dist"],
    "push_z": None,  # the push's height (m); None: searched within the door
    "push_radius": None,  # the push's distance from the hinge (m); None: searched (CLOSE_RADII_FROM_EDGE_M)
    "chair_back": None,  # how far the chair is moved back (m, - forward); 0: not moved; None: the plan picks it
    "close_to_deg": F.CLOSE_TO_DEG,  # swing the door shut until it is open this far (deg)
    "chair_moved": False,  # the chair has been moved as the plan asked: required to execute with a move
    # measure the wheelchair's move since the open first (relocalize.py, with the scene camera) and carry the door file
    # by it. False: the door file as the open left it, shifted only by the move the plan asked for
    "relocalize": True,
}
TRIED = []  # the last close's push starts planned by cuRobo: [(move, radius, z, yaw, via, outcome)] -- for the logs
GEOMETRY_CACHE = {}  # CloseGeometry.push's results this close (run clears it): the same for every wheelchair move
RETREAT_DOOR_DEG = 20.0  # the back-out plans with the door this much further shut than where the push left it
SWEEP_STEP_DEG = 1.0  # the push's contact search: round the hinge this much at a time, then bisected


def holding(settings):
    """True when the close carries the container: run sets it from the gripper at the close's start (closed past
    CLOSE_HOLDING_GRIPPER)."""
    return bool(settings.get("container"))


def _plan_after_move(planner, door, st, settings, shift, close_to_deg, chair_dir, quiet, prefer=None):
    """The close once the chair has moved (`shift`; what an executed close plans), planned afresh up to
    CLOSE_PLAN_ATTEMPTS times. cuRobo's routes are random and it doesn't see the held container, so the same push start
    can carry the container through the door on one route and round it on the next (11-12: two identical dry runs, one
    refused at -9 cm, one planned). Each attempt forgets the legs the last one cached, or it would get the same
    answer. `prefer`: plan_close's."""
    why = ""
    for k in range(F.CLOSE_PLAN_ATTEMPTS):
        if k:
            say(
                f"  the close didn't plan ({' '.join(str(why).split())[:140]}); planning it again "
                f"({k + 1}/{F.CLOSE_PLAN_ATTEMPTS})"
            )
            planner._cache.clear()
            planner._unreachable.clear()
            planner.search()
        motion, info = plan_close(
            planner, door, st, settings, shift, close_to_deg, move=0.0, chair_dir=chair_dir, quiet=quiet, prefer=prefer
        )
        if motion is not None:
            return motion, info
        why = info
    return None, why


PICK_KEYS = ("radius", "z", "yaw", "pitch", "via", "retreat")  # a close plan's push start, as plan_close's info has it


def _pick(info, move):
    """The push start a close plan took (`info`, plan_close's) with the wheelchair move it was for: what a later plan
    of the same close tries first (plan_close's `prefer`)."""
    return {**{k: info.get(k) for k in PICK_KEYS}, "move": float(move), "strategy": LAST_STRATEGY}


def _say_tried():
    """Every push start cuRobo planned in this close and how it ended, for the log (11-12: a refusal named only one,
    so a dry run and an execute couldn't be compared)."""
    if not TRIED:
        return
    say(f"  push starts planned ({len(TRIED)}; move 0 also = the after-move check):")
    for move, radius, z, yaw, via, out in TRIED:
        say(
            f"    move {float(move) * 100:+.0f} cm, {float(radius) * 100:.0f} cm from the hinge, z {float(z):.3f}, "
            f"turned {float(yaw):+.0f} deg{', via the edge' if via else ''}: {' '.join(str(out).split())[:160]}"
        )


def gripper_holds(st):
    """True when the arm state `st`'s gripper is closed: the hand holds the container."""
    return float(st["gripper_pos"]) > F.CLOSE_HOLDING_GRIPPER


def _box_gap(points, box):
    """Smallest signed distance (m) from `points` to obstacle dict `box` (yaw-only), negative inside."""
    c = np.asarray(box["position"], float)
    rot = R.from_euler("z", box["rpy_deg"][2], degrees=True)
    local = rot.inv().apply(np.asarray(points, float) - c)
    q = np.abs(local) - np.asarray(box["dims"], float) / 2
    return float(np.min(np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)))


def _box_gaps(points, box):
    """_box_gap for many point sets at once: `points` (N, M, 3) -> (N,), each set's smallest signed distance to `box`
    (yaw only). One numpy pass: the close's geometry checks thousands of hand poses (11-12: 357k calls one at a time
    were 55 of a close's 87 s)."""
    a = np.radians(box["rpy_deg"][2])
    c, s = np.cos(a), np.sin(a)
    d = np.asarray(points, float) - np.asarray(box["position"], float)
    local = np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], axis=-1)
    q = np.abs(local) - np.asarray(box["dims"], float) / 2
    gap = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)
    return gap.min(axis=-1)


def _pack(boxes):
    """Obstacle dicts `boxes` (yaw only) as arrays for _packed_gaps: centres (B, 3), half dims (B, 3), cos and sin of
    their yaws (B,)."""
    a = np.radians(np.array([b["rpy_deg"][2] for b in boxes], float))
    centres = np.array([b["position"] for b in boxes], float).reshape(-1, 3)
    half = (np.array([b["dims"] for b in boxes], float) / 2).reshape(-1, 3)
    return centres, half, np.cos(a), np.sin(a)


def _packed_gaps(points, packed):
    """min over the boxes of _box_gaps(points, box), every box (_pack's) in one numpy pass: `points` (N, M, 3) ->
    (N,). The same arithmetic, element by element, as _box_gaps, so the same values."""
    centres, half, c, s = packed
    d = np.asarray(points, float)[None] - centres[:, None, None, :]
    c, s = c[:, None, None], s[:, None, None]
    local = np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], d[..., 2]], axis=-1)
    q = np.abs(local) - half[:, None, None, :]
    gap = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)
    return gap.min(axis=-1).min(axis=0)


def _bisect_grid(f, lo, hi, steps, per_call=6):
    """The bisection `steps` halvings of [lo, hi] toward where f (positions (K,) -> (K,) values) drops to <= 0 would
    end on (lo, hi), from f evaluated per_call halvings at a time: the 2**per_call - 1 points those halvings could
    visit, in one call, then the halvings replayed on them. With lo and the width binary fractions, the same points
    and so the same answer as halving one f at a time."""
    done = 0
    while done < steps:
        k = min(per_call, steps - done)
        n = 2**k
        grid = lo + (hi - lo) * np.arange(1, n) / n
        clear = f(grid) > 0.0
        i, j = 0, n  # the interval [lo + i/n, lo + j/n] of the grid, halved k times
        for _ in range(k):
            m = (i + j) // 2
            i, j = (m, j) if clear[m - 1] else (i, m)
        lo, hi = grid[i - 1] if i else lo, grid[j - 1] if j < n else hi
        done += k
    return lo, hi


def _box_corners_at(box, z):
    """The 4 corners of obstacle dict `box` (yaw only) in plan, at height `z`."""
    c = np.asarray(box["position"], float)
    d = np.asarray(box["dims"], float) / 2
    rot = R.from_euler("z", box["rpy_deg"][2], degrees=True)
    return [np.r_[(c + rot.apply([x, y, 0.0]))[:2], z] for x in (-d[0], d[0]) for y in (-d[1], d[1])]


def _hand_grid(box, n=4):
    """Points on the surface of box ((x0, x1), (y0, y1), (z0, z1)) (corners included), in its own frame."""
    axes = [np.linspace(lo, hi, n) for lo, hi in box]
    pts = []
    for k in range(3):  # each pair of opposite faces: a grid on it
        for side in box[k]:
            g = np.meshgrid(*[axes[i] if i != k else np.array([side]) for i in range(3)], indexing="ij")
            pts.append(np.stack([x.ravel() for x in g], axis=1))
    return np.vstack(pts)


_HAND_GRID = {}


def _hand_points(pos, quat, n=4):
    """Points on the surface of the hand's box (HAND_BOX_TOOL_M; corners included), in arm_mount."""
    key = (n, tuple(map(tuple, F.HAND_BOX_TOOL_M)))
    if key not in _HAND_GRID:
        _HAND_GRID[key] = _hand_grid(F.HAND_BOX_TOOL_M, n)
    return np.asarray(pos, float) + R.from_quat(quat).apply(_HAND_GRID[key])


def _sphere_dirs(n=40):
    """`n` directions spread over the unit sphere (Fibonacci)."""
    k = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * k / n), np.pi * (1 + 5**0.5) * k
    return np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


_DIRS = _sphere_dirs()


def container_centre(pos, quat):
    """The held container's centre (arm_mount) with the tool at (`pos`, `quat`)."""
    return np.asarray(pos, float) + R.from_quat(quat).apply([0.0, 0.0, F.CONTAINER_CENTRE_TOOL_M])


def body_points(pos, quat, container):
    """Points on what may touch the door: the hand's real box, and with `container` the held container (a sphere)."""
    pts = _hand_points(pos, quat)
    if container:
        pts = np.vstack([pts, container_centre(pos, quat) + _DIRS * (F.CONTAINER_M / 2)])
    return pts


def hand_gap(model, deg, pos, quat):
    """How far the hand's real box (HAND_BOX_TOOL_M) is from the door slab open `deg` (m, negative: into it)."""
    return min(_box_gap(_hand_points(pos, quat), b) for b in model.slab(deg))


class CloseGeometry:
    """Where the close's hand goes, for the door `door` (as planned: shifted) open `deg0`, the hand turned `quat`, the
    push at height `z`; `container`: the hand holds the container (a sphere carried with it)."""

    def __init__(self, door, deg0, quat, z, settings, stop_deg, container=False):
        self.model = FridgeModel(door)
        self.df = df = self.model.df
        self.deg0, self.quat, self.z, self.stop_deg = deg0, np.asarray(quat, float), float(z), float(stop_deg)
        self.s = settings
        self.container = container
        self.fwd = np.r_[-df.n, 0.0]  # into the fridge, the closed door's normal
        self.side = np.r_[-df.e, 0.0]  # along the closed door, toward the hinge
        self.h = np.r_[df.hinge[:2], self.z]
        self.door_box = self.model.slab(deg0) + self.model.handle(deg0)  # the open door -- cuRobo's route avoids it too
        self.end_door = self.model.slab(self.stop_deg) + self.model.handle(self.stop_deg)  # where the push leaves it

    def b_of(self, p):
        return float((np.asarray(p) - self.h) @ self.fwd)

    def radii(self):
        """The push's distances from the hinge to try (the tool point's), furthest first."""
        if self.s.get("push_radius") is not None:
            return [float(self.s["push_radius"])]
        return [self.df.length - d for d in sorted(F.CLOSE_RADII_FROM_EDGE_M) if self.df.length - d > 0.1]

    def at(self, radius, deg):
        """The tool point `radius` from the hinge where the door's mid-plane would be open `deg`."""
        return self.df.pos(radius, 0.0, deg, self.z)

    def body(self, pos):
        return body_points(pos, self.quat, self.container)

    def _body_offsets(self):
        """body()'s points relative to the tool point: the hand's orientation is fixed for this geometry, so every pose
        of it is these offsets moved (computed once)."""
        if getattr(self, "_off", None) is None:
            self._off = body_points(np.zeros(3), self.quat, self.container)
        return self._off

    def clear_of_door(self, pos):
        """How far (m) the hand and the container at tool position `pos` are from the open door and the cabinet
        (negative: into them)."""
        return float(self.clear_of_door_many(np.asarray(pos, float)[None, :])[0])

    def clear_of_door_many(self, positions):
        """clear_of_door for tool positions (N, 3) at once -> (N,)."""
        pts = np.asarray(positions, float)[:, None, :] + self._body_offsets()[None, :, :]
        if getattr(self, "_door_packed", None) is None:
            self._door_packed = _pack(self.door_box + self.model.body())
        return _packed_gaps(pts, self._door_packed)

    def at_many(self, radius, degs):
        """at() for many door angles (deg) -> (N, 3): the tool point `radius` from the hinge on the door's mid-plane."""
        df = self.df
        a = df.sign * np.radians(np.asarray(degs, float))
        w = df.e * radius + df.n * df.mid
        xy = df.hinge[:2] + np.stack([np.cos(a) * w[0] - np.sin(a) * w[1], np.sin(a) * w[0] + np.cos(a) * w[1]], axis=1)
        return np.column_stack([xy, np.full(len(a), self.z)])

    def push_start(self, radius):
        """The door angle (deg) round the hinge where the push starts at `radius`: the first past the open door, every
        CLOSE_START_STEP_DEG up to CLOSE_START_MAX_DEG, whose hand (and container) clears the door and the cabinet by
        CLOSE_START_GAP_M; None if none does. Every angle checked in one pass."""
        n = int(np.floor((F.CLOSE_START_MAX_DEG + 1e-9 - self.deg0) / F.CLOSE_START_STEP_DEG))
        if n < 1:
            return None
        degs = self.deg0 + F.CLOSE_START_STEP_DEG * np.arange(1, n + 1)
        ok = np.nonzero(self.clear_of_door_many(self.at_many(radius, degs)) >= F.CLOSE_START_GAP_M)[0]
        return float(degs[ok[0]]) if len(ok) else None

    def sweep(self, radius, deg0, draw_in=True):
        """The push's points [(deg turned round the hinge, pos)] from the start (`radius`, `deg0`) toward shut until the
        hand or the container touches the door at stop_deg (its handle included); None if it never would. The push
        spirals in from `radius` to CLOSE_PUSH_END_RADIUS_M (if further out) as it turns: out at the edge while the
        door is wide open (leverage), nearer the hinge -- and the arm -- by the end (a whole ~100 deg at the edge ran
        the arm into its joint limits, 11-10 sim); anywhere on the door keeps it pushed. `draw_in` False: at `radius`
        all the way round (holding: a container out past the handle is not drawn in across it)."""
        p0 = self.at(radius, deg0)
        v0 = p0 - self.h
        r0 = float(np.linalg.norm(v0[:2]))
        r1 = min(r0, F.CLOSE_PUSH_END_RADIUS_M) if draw_in else r0
        span = max(deg0 - self.stop_deg, 1.0)
        off = self._body_offsets()
        end_door = _pack(self.end_door)

        def at_many(ds):  # the start turned d deg round the hinge toward shut, drawn in (the hand's orientation kept)
            ds = np.asarray(ds, float)
            a = self.df.sign * np.radians(-ds)
            xy = np.stack([np.cos(a) * v0[0] - np.sin(a) * v0[1], np.sin(a) * v0[0] + np.cos(a) * v0[1]], axis=1)
            xy *= ((r0 + (r1 - r0) * np.minimum(ds / span, 1.0)) / r0)[:, None]
            return self.h + np.column_stack([xy, np.full(len(ds), v0[2])])

        def gaps(ds):  # the hand (and container) to the door at stop_deg, for each d
            pts = at_many(ds)[:, None, :] + off[None, :, :]
            return _packed_gaps(pts, end_door)

        step, limit = SWEEP_STEP_DEG, deg0 - self.stop_deg + 30.0
        if gaps([0.0])[0] <= 0.0:
            return None
        # every whole step round, at once: the first that touches (as stepping one at a time, giving up past `limit`)
        k_max = int(np.floor(limit / step)) + 1
        hit = np.nonzero(gaps(step * np.arange(1, k_max + 1)) <= 0.0)[0]
        if not len(hit):
            return None
        d = step * float(hit[0])  # the last step still clear of the door
        _, d_end = _bisect_grid(gaps, d, d + step, 12)  # land on the touch: 12 halvings of the step
        n = max(1, int(np.ceil(d_end / F.CLOSE_POINT_DEG)))
        if not self.meets_door_everywhere(p0):
            return None
        ds = d_end * np.arange(1, n + 1) / n
        return list(zip(ds.tolist(), at_many(ds), strict=True))

    def handle_ring(self):
        """Every place the handle box can be as the door turns about its hinge: (nearest, furthest) distance from the
        hinge axis, (bottom, top) height. It turns with the door, so whatever stays out of this ring -- or above or
        below it -- can't touch the handle at any door angle: the handle's span along the door, round the hinge."""
        df = self.df
        u = (df.u_handle - HANDLE_WIDTH_M / 2, df.u_handle + HANDLE_WIDTH_M / 2)
        v = sorted((df.mid + df.t / 2, df.mid + df.t / 2 + HANDLE_PROTRUSION_M))
        corners = [np.hypot(a, b) for a in u for b in v]
        nearest = float(np.hypot(np.clip(0.0, *u), np.clip(0.0, *v)))
        z = float(self.model.door.get("handle_mid_z", self.model.door["closed_handle"][2]))
        half = (self.model.handle_length + HANDLE_MOUNTS_M) / 2
        return (nearest, float(max(corners))), (z - half, z + half)

    def container_meets_handle(self, points):
        """Holding: why the container, carried through the push's tool positions `points` (N, 3), could press on the
        handle (it is within the handle's ring -- its span along the door, round the hinge -- at its height, by less
        than CONTAINER_CLEARANCE_M), else "". 12-09 17:14 on the chair: a push whose container met the handle bar's
        side pushed the door from 89 to 46 deg on the bar alone, and the container came out of the hand."""
        if not self.container:
            return ""
        (lo, hi), (z_lo, z_hi) = self.handle_ring()
        r = F.CONTAINER_M / 2 + F.CONTAINER_CLEARANCE_M
        cs = np.array([container_centre(p, self.quat) for p in points])
        rho = np.linalg.norm(cs[:, :2] - self.h[:2], axis=1)
        inside = (rho + r > lo) & (rho - r < hi) & (cs[:, 2] + r > z_lo) & (cs[:, 2] - r < z_hi)
        if not inside.any():
            return ""
        k = int(np.argmax(inside))
        return (
            f"the container would push the handle ({rho[k] * 100:.0f} cm from the hinge at z {cs[k, 2]:.2f}; the "
            f"handle spans {lo * 100:.0f}-{hi * 100:.0f} cm from it, z {z_lo:.2f}-{z_hi:.2f})"
        )

    def meets_door_everywhere(self, p0):
        """True when the push from tool position `p0` meets the door. The door is a slab from the hinge out to its free
        edge (length); the push turns round the hinge at a radius that only shrinks (sweep) and at a height within the
        door. So it meets the door iff, at its start -- its furthest out -- the part of the hand (and container) nearest
        the hinge is within the door's length."""
        radial = (p0 - self.h)[:2] / np.linalg.norm((p0 - self.h)[:2])
        inner = float(np.min((self.body(p0) - self.h)[:, :2] @ radial))  # the body's nearest reach toward the hinge
        return inner <= self.df.length

    def push(self, radius):
        """(start deg, sweep) for a push at `radius` (push_start, sweep), or (None, why). Computed once per close and
        relative to the hinge (GEOMETRY_CACHE): a wheelchair move shifts the door and the hand's start together."""
        key = (
            round(radius, 4),
            round(self.z - float(self.model.door["door_z"][0]), 4),
            tuple(np.round(self.quat, 6)),
            self.container,
            round(self.deg0, 3),
            round(self.stop_deg, 3),
            self.df.sign,
            tuple(np.round(self.df.n, 6)),
        )
        hit = GEOMETRY_CACHE.get(key)
        if hit is None:
            deg0 = self.push_start(radius)
            if deg0 is None:
                hit = (
                    None,
                    f"at {radius * 100:.0f} cm from the hinge no push start clears the door (open "
                    f"{self.deg0:.0f} deg) by {F.CLOSE_START_GAP_M * 100:.0f} cm",
                )
            else:
                sweep = self.sweep(radius, deg0)
                start = self.at(radius, deg0)
                handle = sweep is not None and self.container_meets_handle([start] + [p for _, p in sweep])
                if handle:  # drawn in across the handle? at the start's distance all the way round, if that clears it
                    flat = self.sweep(radius, deg0, draw_in=False)
                    if flat is not None and not self.container_meets_handle([start] + [p for _, p in flat]):
                        sweep, handle = flat, ""
                if handle:
                    hit = (None, f"at {radius * 100:.0f} cm from the hinge {handle}")
                elif sweep is None:
                    hit = (None, f"at {radius * 100:.0f} cm from the hinge the push would miss the door")
                else:
                    hit = (deg0, [(d, p - self.h) for d, p in sweep])
            GEOMETRY_CACHE[key] = hit
        if hit[0] is None:
            return hit
        return hit[0], [(d, self.h + p) for d, p in hit[1]]

    def goals(self, p_now, route_world, radius, via, q_reach=None):
        """The close's goals from the hand at `p_now` for a push at `radius`: to the push start (with `via`: in front
        of the free edge first, then sideways), the push. Returns (goals, info) or (None, why)."""
        deg0, sweep = self.push(radius)
        if deg0 is None:
            return None, sweep
        start = self.at(radius, deg0)
        end = sweep[-1][1]
        q = self.quat
        lvl = pl.HOLD_LEVEL if self.container else pl.HOLD_NONE  # level only for the container: it stays upright
        goals = []
        if via:
            b_edge = min(self.b_of(c) for box in self.door_box for c in _box_corners_at(box, self.z))
            b_safe = min(self.b_of(p_now), b_edge - F.HAND_BOX_TOOL_M[2][1] - 0.06)
            a_now = float((np.asarray(p_now) - self.h) @ self.side)
            a0 = float((start - self.h) @ self.side)
            goals += [
                pl.free(
                    self.h + self.side * a_now + self.fwd * b_safe,
                    q,
                    "back in front of the free edge",
                    route_world,
                    blend=0.05,
                    hold=lvl,
                    world_label="the open door",
                ),
                pl.free(
                    self.h + self.side * a0 + self.fwd * b_safe,
                    q,
                    "sideways past the hinge",
                    route_world,
                    blend=0.05,
                    hold=lvl,
                    world_label="the open door",
                ),
            ]
        if q_reach is not None:  # the arm configuration the search found clear there: cuRobo plans to those joints
            goals.append(
                pl.to_joints(
                    q_reach, start, q, "to the push start", route_world, blend=0.02, world_label="the open door"
                )
            )
        else:
            goals.append(
                pl.free(start, q, "to the push start", route_world, blend=0.02, hold=lvl, world_label="the open door")
            )
        # the push: ONE leg (no stop) through its points round the hinge, the hand as it is
        goals.append(
            pl.through(
                [(p, q) for _, p in sweep],
                f"push {sweep[-1][0]:.0f} deg round the hinge",
                self.model.cabinet(),
                hold=lvl,
                world_label="the cabinet (pushing)",
            )
        )
        return goals, dict(radius=radius, start_deg=deg0, d_end=sweep[-1][0], end=end, start=start)

    def retreat_goals(self, end, first=None):
        """[(goal, length)]: back straight out from the push's end, the first of CLOSE_RETREAT_M (up to retreat_dist)
        that plans; `first` (a length the library says planned nearby) tried first."""
        world = self.model.full(max(self.stop_deg - RETREAT_DOOR_DEG, 0.0))
        out = []
        dists = list(F.CLOSE_RETREAT_M)
        if first is not None and any(abs(d - float(first)) < 1e-9 for d in dists):
            dists = [d for d in dists if abs(d - float(first)) < 1e-9] + [
                d for d in dists if abs(d - float(first)) >= 1e-9
            ]
        for dist in dists:
            if dist <= self.s["retreat_dist"] + 1e-9:
                out.append(
                    (
                        pl.line(
                            end - self.fwd * dist,
                            self.quat,
                            f"back out {dist * 100:.0f} cm",
                            world,
                            contact=False,
                            hold=pl.HOLD_LEVEL if self.container else pl.HOLD_NONE,
                            world_label="the door, further shut",
                        ),
                        dist,
                    )
                )
        return out


def _turn(v, deg, df):
    """Vector `v` (3D, from the hinge) turned `deg` about vertical in the door's opening sense (negative: toward
    shut)."""
    xy = df._rot(deg) @ np.asarray(v, float)[:2]
    return np.r_[xy, v[2]]


def search_starts(planner, geos, heights, turns, st, fridge_boxes, p_now, route_world):
    """The push starts to hand to cuRobo, in order: every height (geos' keys), distance from the hinge (furthest first)
    and hand orientation (`turns`) whose start clears the open door (CloseGeometry.push), within the
    mount's reach and the arm's stretch, that the arm reaches (its own IK, all of a distance's starts and seeds solved
    together) with the whole arm -- its links as capsules -- clear of the door and the cabinet (`fridge_boxes`).
    At most CLOSE_TRIES_PER_RADIUS per distance. Returns ([(radius, z, yaw, geo, joints)], why none).

    Lazy: a distance's starts are worked out in order, SEARCH_CHUNK at a time (geometry, then the IK of the chunk), and
    the distance stops at its CLOSE_TRIES_PER_RADIUS-th clear one -- the same starts, in the same order, as working out
    every one first (ik_batch solves each row on its own), without the geometry and IK of the rest (11-12: computing all
    of them took ~80 of a close's 87 s)."""
    reach = shared.MAX_REACH
    fk = planner.fk
    seeds = np.array([np.asarray(st["position"], float)] + _ik_seeds(fk))
    k = len(seeds)  # every start from every seed, solved together
    radii = next(iter(geos.values())).radii()
    out, counts = [], collections.Counter()
    for radius in radii:
        planner.check_budget()  # the search runs between cuRobo's plans: it counts too

        def starts(radius=radius):  # (z, yaw, geo, start) in the order tried, at most CLOSE_SEARCH_MAX_IK
            n = 0
            for z in heights:
                for yaw, pitch in turns:
                    geo = geos[(z, yaw, pitch)]
                    goals, info = geo.goals(p_now, route_world, radius, via=False)
                    if goals is None:
                        counts[
                            "the container would push the handle" if "handle" in info else "no start clears the door"
                        ] += 1
                        continue
                    start = info["start"]
                    if reach is not None and float(np.linalg.norm(start)) > reach:
                        counts["beyond the arm's reach"] += 1
                        continue
                    if not _within_stretch(fk, start, geo.quat):
                        counts["beyond the arm's stretch"] += 1
                        continue
                    yield z, yaw, geo, start
                    n += 1
                    if n >= F.CLOSE_SEARCH_MAX_IK:
                        return

        gen, n_here = starts(), 0
        while n_here < F.CLOSE_TRIES_PER_RADIUS:
            chunk = list(itertools.islice(gen, SEARCH_CHUNK))
            if not chunk:
                break
            pos = np.repeat(np.array([h[3] for h in chunk]), k, axis=0)
            quat = np.repeat(np.array([h[2].quat for h in chunk]), k, axis=0)
            q, ok = fk.ik_batch(pos, quat, np.tile(seeds, (len(chunk), 1)))
            for i, (z, yaw, geo, _start) in enumerate(chunk):
                sols = [q[i * k + j] for j in range(k) if ok[i * k + j]]
                clear = next((s_ for s_ in sols if arm_clearance(fk, s_, fridge_boxes) >= F.CLOSE_ARM_CLEAR_M), None)
                if clear is None:
                    counts["no arm configuration clear of the door" if sols else "no arm configuration"] += 1
                    continue
                out.append((radius, z, yaw, geo, clear))
                n_here += 1
                if n_here >= F.CLOSE_TRIES_PER_RADIUS:
                    break
    why = "no push start: " + ", ".join(f"{n} {k_}" for k_, n in counts.most_common()) if not out else ""
    return out, why


SEARCH_CHUNK = 16  # search_starts: push starts worked out (geometry, then IK) this many at a time
# search_starts runs in a forked process of its own (search_starts_apart), as the microwave's plan_apart: in the node
# it shares the interpreter with the callbacks of everything the node takes in during a close (the run's rosbag of both
# cameras, /tf, the base's odometry, the arm's state). Offline (12-09, data/close_speed/gil/node_load.py: the 12-09
# 00:14 hardware close's search, 702 + 26 push starts, every one CPU) it took 6.2 s alone, 10.9 s beside that load
# (345 messages/s, the 12-09 bag's sizes and rates) and 6.6 s forked beside it. False: in the node's own process
SEARCH_APART = True
SEARCH_POLL_S = 0.05  # the node checks for a cancel (and the budget) this often while the forked search runs
_APART = None  # search_starts' arguments for the forked worker: fork copies them (the planner can't be pickled)


def _worker_init():
    """A forked worker dies on SIGTERM, which is how the pool ends it: the node's own handler, inherited, only begins
    the node's stop."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def _search_worker():
    """search_starts in the forked worker, on the arguments _APART had at the fork. The action's checkpoint reads the
    action's ROS goal handle: not in a forked copy of the node (a lock another thread held at the fork stays held), so
    it is left out here -- the node watches for a cancel meanwhile. The time limits are clocks: they stay. Returns
    ([(radius, z, yaw, pitch, joints)], why, the push geometry worked out here -- GEOMETRY_CACHE's new entries)."""
    planner, geos, *rest = _APART
    planner.checkpoint = lambda: None  # this process's copy of the planner only
    before = set(GEOMETRY_CACHE)
    found, why = search_starts(planner, geos, *rest)
    picks = [(radius, z, yaw, getattr(geo, "pitch", 0), np.asarray(q)) for radius, z, yaw, geo, q in found]
    return picks, why, {k: v for k, v in GEOMETRY_CACHE.items() if k not in before}


def search_starts_apart(planner, geos, heights, turns, st, fridge_boxes, p_now, route_world):
    """search_starts in a forked process (SEARCH_APART), off the node's callbacks: the same push starts, in the same
    order. Meanwhile the node checks the action's cancel and the search's time limits (planner.check_budget) every
    SEARCH_POLL_S; either stops the worker at once. The push geometry the worker works out is kept in GEOMETRY_CACHE, as
    if worked out here (the next wheelchair move's search reuses it)."""
    global _APART
    args = (planner, geos, heights, turns, st, fridge_boxes, p_now, route_world)
    if not SEARCH_APART:
        return search_starts(*args)
    _APART = args
    try:
        with multiprocessing.get_context("fork").Pool(1, _worker_init) as pool:
            res = pool.apply_async(_search_worker)
            give_up = time.monotonic() + F.PLAN_BUDGET_S + 10.0
            while True:
                try:
                    picks, why, cache = res.get(SEARCH_POLL_S)
                    break
                except multiprocessing.TimeoutError:
                    planner.check_budget()  # a cancel or the time limit: leaving the pool kills the worker
                    if time.monotonic() > give_up:
                        raise Refused(
                            "the push-start search stopped answering (its process lost?) -- nothing moved."
                        ) from None
    finally:
        _APART = None
    GEOMETRY_CACHE.update(cache)
    return [(radius, z, yaw, geos[(z, yaw, pitch)], q) for radius, z, yaw, pitch, q in picks], why


_STRETCH = {}
WRIST_BEHIND_TOOL_M = 0.12  # the flange (the wrist's end) this far behind the tool point along its z (planner's note)


def _within_stretch(fk, pos, quat):
    """False when the wrist for a tool at (`pos`, `quat`) is further from the shoulder than the arm ever puts it (the
    most of 3000 random configurations, from its own model): no IK can reach it."""
    if fk not in _STRETCH:
        rng = np.random.default_rng(1)
        lo = np.where(fk.limited, fk.lower, -np.pi)
        hi = np.where(fk.limited, fk.upper, np.pi)
        qs = lo + (hi - lo) * rng.random((3000, len(lo)))
        pos_, quat_ = fk.poses(qs)
        wrist = pos_ - R.from_quat(quat_).apply([0.0, 0.0, WRIST_BEHIND_TOOL_M])
        shoulder = fk.joint_points(np.zeros(len(lo)))[1]
        _STRETCH[fk] = (shoulder, float(np.max(np.linalg.norm(wrist - shoulder, axis=1))) + 0.01)
    shoulder, stretch = _STRETCH[fk]
    wrist = np.asarray(pos, float) - R.from_quat(quat).apply([0.0, 0.0, WRIST_BEHIND_TOOL_M])
    return float(np.linalg.norm(wrist - shoulder)) <= stretch


def arm_clearance(fk, q, boxes):
    """How far (m) the arm at joints `q` -- each link a capsule CLOSE_ARM_RADIUS_M thick along the chain from the
    shoulder to the tool -- is from `boxes` (negative: into one)."""
    pts = fk.joint_points(q)[1:]  # from the shoulder: the base doesn't move
    seg = []
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.03)) + 1)
        seg.append(a + (b - a) * np.linspace(0.0, 1.0, n)[:, None])
    samples = np.vstack(seg)
    return min(_box_gap(samples, b) for b in boxes) - F.CLOSE_ARM_RADIUS_M


def hand_turned(quat, yaw, pitch):
    """The hand at `quat` turned `yaw` deg about vertical, after tipping its approach (tool z) `pitch` deg down."""
    rot = R.from_quat(quat)
    if pitch:
        z = rot.apply([0.0, 0.0, 1.0])
        axis = np.cross(z, [0.0, 0.0, -1.0])  # tipping z toward straight down
        if np.linalg.norm(axis) > 1e-6:
            rot = R.from_rotvec(axis / np.linalg.norm(axis) * np.radians(pitch)) * rot
    return (R.from_euler("z", yaw, degrees=True) * rot).as_quat()


_SEEDS = {}


def _ik_seeds(fk):
    """CLOSE_IK_SEEDS fixed configurations spread over the arm's joint range: where its own IK starts from when the
    close checks a push start is reachable at all."""
    if fk not in _SEEDS:
        rng = np.random.default_rng(0)
        lo = np.where(fk.limited, fk.lower, -np.pi)
        hi = np.where(fk.limited, fk.upper, np.pi)
        _SEEDS[fk] = [lo + (hi - lo) * rng.random(len(lo)) for _ in range(F.CLOSE_IK_SEEDS)]
    return _SEEDS[fk]


# The straight route's failures that the route round the free edge never fixed (every recorded close sweep, 12-08:
# cuRobo's GRAPH_FAIL 0 of 1146, the push with a joint near its limit 0 of 209, FINETUNE_TRAJOPT_FAIL 0 of 19,
# GOAL_IN_LIMIT_MARGIN 0 of 3). It did fix some container, cuRobo-rejected push and level-hold failures: those still
# try it.
VIA_CANNOT_FIX = ("GRAPH_FAIL", "FINETUNE_TRAJOPT_FAIL", "GOAL_IN_LIMIT_MARGIN", "of its limit")


def via_cannot_fix(why):
    """True when the straight route failed in a way the route round the free edge never fixed (VIA_CANNOT_FIX)."""
    return any(f in str(why) for f in VIA_CANNOT_FIX)


def container_leg_gap(fk, leg, boxes):
    """How close (m) the held container comes to `boxes` along one planned leg (about 40 of its points)."""
    gap = np.inf
    if not len(leg.q):
        return gap
    pos, quats = fk.poses(np.asarray(leg.q)[:: max(1, len(leg.q) // 40)])
    for p, q in zip(pos, quats, strict=True):
        c = container_centre(p, q)
        gap = min(gap, min(_box_gap(c[None, :], b) for b in boxes) - F.CONTAINER_M / 2)
    return gap


def max_tilt_deg(fk, qs, quat):
    """Largest tilt (deg) of the tool over joints `qs` away from orientation `quat`: roll and pitch only -- turning
    about vertical is free (as HOLD_LEVEL)."""
    if not len(qs):
        return 0.0
    _, quats = fk.poses(qs)
    up0 = R.from_quat(quat).inv().apply([0.0, 0.0, 1.0])
    ups = R.from_quat(quats).inv().apply([0.0, 0.0, 1.0])
    return float(np.degrees(np.arccos(np.clip(ups @ up0, -1.0, 1.0))).max())


def plan_close(
    planner, door, st, settings, shift, close_to_deg, move=0.0, chair_dir=F.CHAIR_BACK_DIR, quiet=False, prefer=None
):
    """The close from the arm state `st` against `door` shifted by `shift` (the wheelchair's move: `move` m along
    `chair_dir`, as planned): the push starts whose geometry works (distance from the hinge furthest first, then height,
    then hand turn), at most CLOSE_TRIES of them planned by cuRobo; the first whose whole motion plans. Returns (Motion,
    info) or (None, why).

    A preferred push start is checked (as the search checks each) and planned first, its route and back-out first: if
    it plans, the search is skipped. `prefer` (a _pick: the push start an earlier plan of this close took, for the same
    chair position) -- the plan after the move, the re-plan after drive_base's drive and a chair_moved goal after its
    dry run mostly take it again at once; else the close plan library's (CLOSE_LIBRARY: what planned for the nearest
    doors offline). If it doesn't plan, the search runs as without it."""
    deg0 = float(settings["door_deg"] if settings.get("door_deg") is not None else door["door_open_deg"])
    planned = shifted_by(opened(door, deg0), shift)
    model = FridgeModel(planned)
    container = holding(settings)
    if move:  # the arm, held, against the door all along the move
        from .push_open import swept_world

        # the door where it stands now is left out: the hand is already there (the move-0 plan judged that)
        route_world = swept_world(opened(door, deg0), move, chair_dir, skip_start=True)
        blocked = _start_blocked(planner, st, route_world)
        if blocked:  # every push start plans from the arm's start in this world: this move is out
            return None, f"with this move, the arm's start pose is blocked: {blocked}"
    else:
        route_world = model.full(deg0)
    fridge_boxes = model.full(deg0)
    lo, hi = planned["door_z"][0] + F.CLOSE_Z_MARGIN_M, planned["door_z"][1] - F.CLOSE_Z_MARGIN_M
    p_now, quat = np.asarray(st["ee_pos"][:3], float), np.asarray(st["ee_pos"][3:7], float)
    if settings.get("push_z") is not None:
        if not lo <= settings["push_z"] <= hi:
            raise Refused(f"push_z {settings['push_z']:.3f} is not within the door ({lo:.3f}-{hi:.3f}).")
        heights = [float(settings["push_z"])]
    else:  # the whole door, nearest the hand first
        heights = [
            float(z) for z in sorted(np.arange(lo, hi + 1e-9, F.CLOSE_Z_STEP_M), key=lambda z: abs(z - p_now[2]))
        ]
    geos = {}
    turns = [(yaw, pitch) for pitch in ((0,) if container else F.CLOSE_PITCHES_DEG) for yaw in F.CLOSE_YAWS_DEG]
    for z in heights:
        for yaw, pitch in turns:
            geos[(z, yaw, pitch)] = CloseGeometry(
                planned, deg0, hand_turned(quat, yaw, pitch), z, settings, close_to_deg, container
            )
            geos[(z, yaw, pitch)].pitch = pitch
    if prefer is not None and any(prefer.get(k) is None for k in ("radius", "z", "yaw")):
        prefer = None  # a pick from an older door file: plan as before
    source = "this close's earlier plan"
    if prefer is None and CLOSE_LIBRARY is not None:
        from .close_library import door_key

        lib = CLOSE_LIBRARY.prefer(door_key(planned, deg0), strategy(container))
        if lib is not None:
            length = next(iter(geos.values())).df.length
            z0 = float(planned["door_z"][0])
            prefer = dict(lib, radius=length - lib["edge"], z=z0 + lib["z_rel"])
            source = "the close plan library"
    why = ""
    first = _preferred(planner, geos, heights, prefer, st, fridge_boxes, p_now, route_world)
    if prefer is not None and not quiet:
        say(f"  {source}'s push start: " + ("planned first" if first else "not a push start here; searching"))
    if first is not None:
        out, why = _plan_start(
            planner,
            first,
            prefer,
            st,
            settings,
            planned,
            model,
            fridge_boxes,
            p_now,
            quat,
            route_world,
            move,
            container,
            deg0,
            close_to_deg,
            quiet,
        )
        if out is not None:
            return out
        if why.startswith("with this move, the arm's start pose is blocked"):
            return None, why
    cands, search_why = search_starts_apart(planner, geos, heights, turns, st, fridge_boxes, p_now, route_world)
    if not cands:
        return None, why or search_why
    for cand in cands[: F.CLOSE_TRIES]:
        if first is not None and _same_start(cand, first):
            continue  # planned above
        out, why = _plan_start(
            planner,
            cand,
            None,
            st,
            settings,
            planned,
            model,
            fridge_boxes,
            p_now,
            quat,
            route_world,
            move,
            container,
            deg0,
            close_to_deg,
            quiet,
        )
        if out is not None:
            return out
        if why.startswith("with this move, the arm's start pose is blocked"):
            return None, why
    return None, why


def _same_start(a, b):
    return abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6 and a[2] == b[2] and a[3].pitch == b[3].pitch


def _start_blocked(planner, st, world):
    """Why cuRobo rejects the arm held still at its start in `world` (Planner._stationary: ~10 ms), or "": a start
    every plan from there would be refused at."""
    if getattr(planner, "_stationary", None) is None or not pl.STATIONARY_START_CHECK:
        return ""
    planner.push_world(world, "the open door, swept along the move")
    res = planner._stationary(list(map(float, st["position"])), "check the close's start (stationary)")
    if res.success:
        return ""
    msg = " ".join(str(res.message).split())
    return msg if ("START_STATE" in msg or "collision" in msg.lower()) else ""


def _start_not_clear(planner, st):
    """cuRobo's reason the arm, held still at its start, is refused in a world without the fridge (the chair, the user
    and the floor: its own layers), or "". Those move with the wheelchair, so no move clears them: the close refuses at
    once instead of searching every push start at every move first (12-08: 49 s on the chair, the hand holding the
    container 13 mm into the user's torso layer). The stationary check (~10 ms) first; when it fails, a plan from the
    start to itself for cuRobo's reason (as the open's preflight_start), and only a START_STATE answer counts."""
    if getattr(planner, "_stationary", None) is None or not pl.STATIONARY_START_CHECK:
        return ""
    planner.push_world([], "no fridge: the arm's start against the chair and the user")
    q = list(map(float, st["position"]))
    if planner._stationary(q, "check the close's start (stationary)").success:
        return ""
    checked = planner._ask(
        lambda: planner.arm.plan_to_joints(q, q, **planner.request_kwargs()), "check the close's start"
    )
    msg = " ".join(str(checked.message).split())
    return "" if checked.success or "START_STATE" not in msg else msg


def library_moves(door, deg0, moves, chair_dir, container):
    """(moves to try, in order; [(move, planned, recorded)] left out), by CLOSE_LIBRARY's record of the door each move
    puts in front of the arm: first the moves whose door it saw plan nearby, then those it has no record near (each
    group smallest first, as `moves`); left out, the moves where every door it recorded within LIBRARY_MOVE_NEAR_M --
    at least LIBRARY_SKIP_MIN of them -- refused. Without a library: (moves, [])."""
    if CLOSE_LIBRARY is None or len(moves) < 2:
        return list(moves), []
    from .close_library import door_key

    seen, unknown, skipped = [], [], []
    for move in moves:
        planned = shifted_by(opened(door, deg0), np.asarray(chair_dir, float) * move)
        ok, n = CLOSE_LIBRARY.feasible(door_key(planned, deg0), strategy(container), radius=LIBRARY_MOVE_NEAR_M)
        if ok:
            seen.append(move)
        elif n >= LIBRARY_SKIP_MIN:
            skipped.append((move, ok, n))
        else:
            unknown.append(move)
    return seen + unknown, skipped


def _preferred(planner, geos, heights, prefer, st, fridge_boxes, p_now, route_world):
    """`prefer`'s push start as search_starts would hand it on -- (radius, z, yaw, geo, joints) -- if it passes every
    check search_starts makes (its start clears the open door, within reach and stretch, an arm configuration clear of
    the door and the cabinet), else None."""
    if prefer is None:
        return None
    z = next((h for h in heights if abs(h - float(prefer["z"])) < 1e-6), None)
    key = next(
        (
            k
            for k in geos
            if k[0] == z and float(k[1]) == float(prefer["yaw"]) and float(k[2]) == float(prefer.get("pitch") or 0)
        ),
        None,
    )
    if key is None:
        return None
    geo = geos[key]
    radius = next((r for r in geo.radii() if abs(r - float(prefer["radius"])) < 1e-6), None)
    if radius is None:
        return None
    goals, info = geo.goals(p_now, route_world, radius, via=False)
    if goals is None:
        return None
    start, fk = info["start"], planner.fk
    if shared.MAX_REACH is not None and float(np.linalg.norm(start)) > shared.MAX_REACH:
        return None
    if not _within_stretch(fk, start, geo.quat):
        return None
    seeds = np.array([np.asarray(st["position"], float)] + _ik_seeds(fk))
    q, ok = fk.ik_batch(
        np.repeat(start[None], len(seeds), axis=0), np.repeat(geo.quat[None], len(seeds), axis=0), seeds
    )
    clear = next(
        (s_ for s_, o in zip(q, ok, strict=True) if o and arm_clearance(fk, s_, fridge_boxes) >= F.CLOSE_ARM_CLEAR_M),
        None,
    )
    if clear is None:
        return None
    return radius, z, key[1], geo, clear


def _plan_start(
    planner,
    cand,
    prefer,
    st,
    settings,
    planned,
    model,
    fridge_boxes,
    p_now,
    quat,
    route_world,
    move,
    container,
    deg0,
    close_to_deg,
    quiet,
):
    """cuRobo's close from push start `cand` (search_starts'): its route, straight then in front of the free edge
    (`prefer`'s first, if it says), the push and the back-out. Returns ((Motion, info), "") or (None, why)."""
    radius, z, yaw, geo, q_reach = cand
    why = ""
    vias = (True, False) if prefer is not None and prefer.get("via") else (False, True)
    for via in vias:
        goals, info = geo.goals(p_now, route_world, radius, via, q_reach=None if container else q_reach)

        n_route = len(goals) - 1  # every leg but the last, the push

        def container_clear(k, leg, n_route=n_route):
            """cuRobo doesn't see the container: each leg of its route to the push start (all but the push), checked
            as it is planned -- a route that already fails doesn't have its push leg planned too."""
            if not container or k >= n_route:
                return ""
            gap = container_leg_gap(planner.fk, leg, fridge_boxes)
            if gap >= F.CONTAINER_CLEARANCE_M:
                return ""
            return f"the container would pass {gap * 100:.1f} cm from the door or cabinet on the way to the push"

        # from where the arm is: a start inside an obstacle raises StartNotClear (run then tries the other moves if
        # only the fridge's boxes block it) -- but not with the door swept along a wheelchair move in the world,
        # where it rules out that move only
        motion, why = planner.motion(
            goals, st["position"], start_pose=(p_now, quat), from_arm=not move, check=container_clear
        )
        TRIED.append((move, radius, z, yaw, via, "route + push planned" if motion is not None else str(why)[:200]))
        if motion is None:
            if "START_STATE" in str(why) and str(why).startswith(f"{goals[0].label}:"):
                # the arm's own start is blocked in this move's world (the door swept along it): every start, hand
                # turn and route starts from there and plans in that same world -- this move is out
                return None, f"with this move, the arm's start pose is blocked: {why}"
            why = f"{radius * 100:.0f} cm from the hinge, z {z:.3f}, hand turned {yaw:+.0f} deg: {why}"
            # a pose of the straight route can't be reached at all, or a failure the route round never fixed: the route
            # round won't help (but the route round's own failure, when the preference tried it first, leaves the
            # straight route to try)
            if (pl.goal_unreachable(why) or via_cannot_fix(why)) and not via:
                break
            continue
        back, retreat = None, None
        for g, dist in geo.retreat_goals(info["end"], first=prefer.get("retreat") if prefer else None):
            back, _ = planner.motion([g], motion.q_end, start_pose=(info["end"], geo.quat))
            if back is not None:
                retreat = dist
                break
        if back is None:
            why = f"{radius * 100:.0f} cm from the hinge, z {z:.3f}, hand turned {yaw:+.0f} deg: no back-out plans"
            TRIED.append((move, radius, z, yaw, via, why))
            break
        motion = pl.Motion(motion.goals + back.goals, motion.legs + back.legs, motion.q0)
        info.update(
            z=z,
            via=via,
            deg0=deg0,
            model=model,
            yaw=yaw,
            pitch=getattr(geo, "pitch", 0),
            edge=float(geo.df.length - radius),
            z_rel=float(z - float(planned["door_z"][0])),
            retreat=retreat,
        )
        if not quiet:
            say(
                f"  push {radius * 100:.0f} cm from the hinge at z {z:.3f}, "
                f"starting at {info['start_deg']:.0f} deg "
                f"round it (the door open {deg0:.0f}), the hand turned {yaw:+.0f} deg, tipped "
                f"{getattr(geo, 'pitch', 0):.0f} deg down; {info['d_end']:.0f} deg round to the door at "
                f"{close_to_deg:.0f} deg"
                + (" (via in front of the free edge)" if via else "")
                + (", holding the container" if container else "")
            )
        return (motion, info), ""
    return None, why


CLOSE_LIBRARY = None  # close_library.CloseLibrary the node loads (close_library param); None: none
LIBRARY_SKIP_MIN = 2  # a wheelchair move is skipped when at least this many doors the library recorded near its door
# all refused (library_moves) ...
LIBRARY_MOVE_NEAR_M = 0.04  # ... within this (close_library's distance): the library's grid and the moves are 5 cm
# apart, so every door finds its nearest recorded ones, not the next row's
# the close's search (every wheelchair move, and the re-plan after a drive) refuses past this (s); 0: only
# PLAN_BUDGET_S. The node's close_plan_s. 40 s, as the hook open's preflight: offline, 292 of 300 closes that planned
# did within it (the 8 slower: holding, at the region's edge, after a failed search with no wheelchair move)
CLOSE_PLAN_S = 40.0

FLICK, PUSH = "flick", "push"  # the close's strategies (strategy())
LAST_STRATEGY = None  # the last close's strategy (FLICK, PUSH): the node reports it
LAST_STILL_S = None  # the last executed close: s from its goal to its first motion (say_still); None: none ran
LAST_STOP = None  # the last executed close that stopped short: stopped_where's {"phase", "text"}; None: none did


def stopped_where(st, motion, info, fk, close_to_deg):
    """Where an executed close that stopped short (a driver error, the e-stop, a force limit) left the arm and the
    door, from the arm's joints `st` against the trajectory it ran (`motion`, joined; `info`: plan_close's): before
    the push start (the door as it was), during the push (the hand at the door: pushed part way), or backing out (the
    push done). Returns {"phase", "text"}: the text says what to do next."""
    q = np.asarray(st["position"], float)
    plan = motion.joined
    i = int(np.argmin(np.max(np.abs((plan.q - q + np.pi) % (2 * np.pi) - np.pi), axis=1)))
    pos, _ = fk.poses(plan.q)
    i_start = int(np.argmin(np.linalg.norm(pos - np.asarray(info["start"]), axis=1)))
    i_end = int(np.argmin(np.linalg.norm(pos - np.asarray(info["end"]), axis=1)))
    deg0 = float(info["deg0"])
    if i < i_start:
        return dict(
            phase="route",
            text=f"on its way to the push start, before the hand reached the door: the door is as it was "
            f"(~{deg0:.0f} deg open). Sending the close again plans from where the arm is.",
        )
    if i < i_end:
        return dict(
            phase="push",
            text=f"during the push, the hand at the door: the door is pushed part way (between ~{close_to_deg:.0f} "
            f"and ~{deg0:.0f} deg open). Sending the close again plans from where the arm is, round behind the door "
            "again; if it refuses because the arm's start is blocked, move the arm back off the door first "
            "(keeping the container upright if it holds one).",
        )
    return dict(
        phase="back-out",
        text=f"backing out after the push: the door was pushed to ~{close_to_deg:.0f} deg to swing shut (saved: a "
        "close sent again has nothing to push). Move the arm clear of the door before the next goal.",
    )


def say_still(t_goal, spent, what):
    """Log how long the wheelchair user waited, still, from the goal to the close's first motion (`what` starts it),
    and where that time went (`spent`: {step: s}); kept in LAST_STILL_S."""
    global LAST_STILL_S
    LAST_STILL_S = time.monotonic() - t_goal
    parts = [f"{k} {v:.1f} s" for k, v in spent.items()]
    rest = LAST_STILL_S - sum(spent.values())
    say(f"  still {LAST_STILL_S:.1f} s from the goal until {what}: " + ", ".join([*parts, f"the rest {rest:.1f} s"]))


def strategy(container):
    """The close's strategy: the flick holding the container (the gripper closed at its start), else the push."""
    return FLICK if container else PUSH


def flick_scale(speed):
    """The flick's push leg speed (a fraction of its full speed, Planner.join's Goal.speed) at the goal's `speed`."""
    return float(min(1.0, max(0.01, F.CLOSE_FLICK_SCALE * float(speed) / F.CLOSE_SPEED)))


def set_flick(motion, scale):
    """The flick: `motion`'s push leg (the scripted leg through the door's arc) at `scale` instead of the contact cap.
    Its path and every other leg unchanged. Returns how many legs it set (1 for a planned close)."""
    n = 0
    for goal in motion.goals:
        if goal.path == "through":
            goal.speed = scale
            n += 1
    return n


LAST_MOVE_WHY = []  # the last close: [(wheelchair move, why it didn't plan)] for each move tried that didn't
LAST_INFO = None  # the last close plan's push (radius, height, hand turn, start and push angles): for the logs
LAST_CHAIR_BACK = None  # the move the last close planned with (m, + back): the node says it where the goal was sent


def how_moved(move):
    if not move:
        return "none"
    return f"~{abs(move) * 100:.0f} cm {'back' if move > 0 else 'forward'}"


def move_chair(chair_back):
    """What the person does to the wheelchair (`chair_back` m: + back, - forward), as the close's and open's messages
    say it."""
    if chair_back < 0:
        return f"Move the WHEELCHAIR straight forward ~{-chair_back * 100:.0f} cm (toward the fridge, not turning it)"
    return f"Move the WHEELCHAIR straight back ~{chair_back * 100:.0f} cm (away from the fridge, without turning it)"


def run(
    ai,
    planner,
    execute,
    chair_back=None,
    close_to_deg=F.CLOSE_TO_DEG,
    chair_moved=False,
    chair_back_dir=F.CHAIR_BACK_DIR,
    speed=1.0,
    log_args=None,
    drive_chair=None,
    pushing=contextlib.nullcontext,
    world_holding=None,
    goal_t0=None,
    scene=None,
    **settings,
):
    """The close as the node runs it, logged to RUNS_DIR/<time>_close. `planner`: this action's planning.Planner.
    `pushing()`: a context entered for the close's arm motion (its contact with the door).
    `settings`: GOAL_SETTINGS' (door_deg, push_z, ...). `chair_back` None: the smallest move that plans, saved in the
    door file; an execute goal with chair_moved uses the saved one. `drive_chair` (the goal's drive_base): an execute
    goal drives the chair itself instead of needing `chair_moved`. `world_holding`: what the orchestrator's world state
    says the gripper holds (logged against the gripper, which picks the strategy). `goal_t0` (time.monotonic()): when
    the goal arrived (the node's); None: now. `scene`: the scene camera (perception.WristCamera on its topics), which
    measures the wheelchair's move since the open (relocalize); None: the door file as it is. Returns True when it
    finished (or the dry run passed); raises Refused."""
    global LAST_CHAIR_BACK, LAST_INFO, LAST_STRATEGY, LAST_STILL_S, LAST_STOP
    LAST_CHAIR_BACK, LAST_INFO, LAST_STRATEGY, LAST_STILL_S, LAST_STOP = None, None, None, None, None
    t_goal = time.monotonic() if goal_t0 is None else float(goal_t0)
    spent = {}  # where the time before the first motion went (s): the scene look, the plan search
    LAST_MOVE_WHY.clear()
    TRIED.clear()
    GEOMETRY_CACHE.clear()
    settings = {
        **{k: v for k, v in GOAL_SETTINGS.items() if k not in ("chair_back", "close_to_deg", "chair_moved")},
        **{k: v for k, v in settings.items() if v is not None or k in ("door_deg", "push_z")},
    }

    def task():
        global LAST_CHAIR_BACK, LAST_INFO, LAST_STRATEGY, LAST_STOP
        nonlocal chair_back
        door = load_door()
        if "open_sign" not in door or door.get("door_open_deg") is None:
            raise Refused(f"{dc.DOOR_FILE} has no opened door: the swing writes it.")
        # where the fridge is now: the wheelchair may have been moved by hand since the open. In memory only (the door
        # file and the open's reference frame stay a pair); None: no reference, the door file as before
        t_look = time.monotonic()
        door, measured = (
            relocalize.relocalize(scene, door, poll=planner.checkpoint)
            if settings.get("relocalize", True)
            else (door, None)
        )
        spent["scene look"] = time.monotonic() - t_look
        deg = settings["door_deg"] if settings.get("door_deg") is not None else door["door_open_deg"]
        if float(deg) <= close_to_deg:
            # The close swings the door from where it is to close_to_deg: from at or under it there is nothing to push,
            # and every push start's door is somewhere else. The search would try them all, at every wheelchair move,
            # before refusing (12-08: 49 s for a door file left at 8 deg by an open that lost the bar at ~92 deg).
            raise Refused(
                f"the door is open only ~{float(deg):.0f} deg "
                + ("(the goal's door_deg)" if settings.get("door_deg") is not None else f"by {dc.DOOR_FILE}")
                + f", at or under the {close_to_deg:.0f} deg the close pushes it to: nothing to close. If it is open "
                "wider (an open that stopped part way leaves the angle it had saved), send the close with door_deg set "
                "to how far it is open."
            )
        st = ai.get_state()
        settings["container"] = gripper_holds(st)  # the gripper closed: it holds the container, carried with the hand
        LAST_STRATEGY = strategy(holding(settings))
        say(
            f"fridge close: door from {dc.DOOR_FILE}, open ~{door['door_open_deg']:.0f} deg; pushed to "
            f"~{close_to_deg:.0f} deg; "
            + (f"holding a {F.CONTAINER_M * 100:.1f} cm container" if holding(settings) else "no container")
            + f"; gripper {float(st['gripper_pos']):.3f} (left as is); strategy: "
            + (
                f"the flick (push at {flick_scale(speed):.2f} of full speed, the door coasts shut)"
                if LAST_STRATEGY == FLICK
                else "the push (at the contact cap)"
            )
        )
        if world_holding is not None and bool(world_holding) != holding(settings):
            say(
                "  the world state "
                + (f"says the gripper holds {world_holding}" if world_holding else "records nothing in the gripper")
                + f", but it reads {'closed' if holding(settings) else 'open'}: the gripper decides"
            )
        found = None
        # the move the plan asked for was made (a dry run with chair_moved plans exactly what that execute will)
        if chair_back is None and chair_moved:
            if door.get("close_chair_back") is None:
                raise Refused("chair_moved, but no close has planned a wheelchair move: send a dry run first.")
            chair_back = float(door["close_chair_back"])
            say(
                f"the wheelchair was moved {how_moved(chair_back)}, as the last close plan asked"
                + (" (where it really went: measured above)" if measured is not None else "")
            )
        moves = F.CLOSE_CHAIR_MOVES_M if chair_back is None else (float(chair_back),)
        # with the chair already moved (chair_moved), the door is where the move put it: no move left to make
        moved_already = bool(chair_moved)
        # the push start the plan that asked for this move took (its dry run): planned first (plan_close's prefer)
        pick = door.get("close_pick") or None
        prefer = (
            pick
            if moved_already and pick and pick.get("strategy") == LAST_STRATEGY and pick.get("move") == chair_back
            else None
        )
        why = ""
        planner.search()
        blocked = _start_not_clear(planner, st)
        if blocked:
            # go_to_start is a joint move with no level hold: holding, it would tip the container (as close_base's home)
            raise pl.StartNotClear(
                f"the arm's start pose is not clear in cuRobo's world even without the fridge: {blocked} -- no plan "
                "can start from it, with any wheelchair move. "
                + (
                    "Move the arm clear first, keeping the container upright (not go_to_start: its joint move would "
                    "tip it)"
                    if holding(settings)
                    else "Move the arm out first (e.g. the go_to_start action: the web app's Fridge pose)"
                )
            )
        all_moves = moves
        skipped = []
        if chair_back is None:  # the move search: the moves the library saw plan first, those it saw refuse left out
            deg_now = float(settings["door_deg"] if settings.get("door_deg") is not None else door["door_open_deg"])
            moves, skipped = library_moves(door, deg_now, moves, chair_back_dir, holding(settings))
            if skipped or list(moves) != list(all_moves):
                say(
                    "  close plan library: wheelchair moves in the order "
                    + ", ".join(f"{m * 100:+.0f} cm" for m in moves)
                    + (
                        "; left out (every door it recorded near refused): "
                        + ", ".join(f"{m * 100:+.0f} cm ({n} refused)" for m, _, n in skipped)
                        if skipped
                        else ""
                    )
                )
            for move, _, n in skipped:
                LAST_MOVE_WHY.append((move, f"left out: the {n} doors the close plan library recorded near refused"))
            if not moves:
                lo, hi = min(all_moves), max(all_moves)
                raise Refused(
                    f"no wheelchair move from {-lo * 100:.0f} cm forward to {hi * 100:.0f} cm back lets the close "
                    "plan: at every one, each door the close plan library recorded near refused -- refusing before "
                    "planning, nothing moved."
                )
        t_search, timed = time.monotonic(), []
        # the search's time limit (CLOSE_PLAN_S): every cuRobo request is cut off at it, and the close refuses with
        # what it tried, inside the orchestrator's action limit -- not after the planner's whole budget (PLAN_BUDGET_S)
        out_of_time, previous_deadline = None, planner.deadline
        if CLOSE_PLAN_S:
            limit = time.monotonic() + CLOSE_PLAN_S
            planner.deadline = limit if previous_deadline is None else min(previous_deadline, limit)
        try:
            for move in moves:
                t_move = time.monotonic()
                # measured after the move: the measured move is in the door already, the planned one isn't added
                shift = (
                    np.zeros(2) if moved_already and measured is not None else np.asarray(chair_back_dir, float) * move
                )
                try:
                    if moved_already:
                        motion, info = _plan_after_move(
                            planner, door, st, settings, shift, close_to_deg, chair_back_dir, chair_back is None, prefer
                        )
                    else:
                        motion, info = plan_close(
                            planner,
                            door,
                            st,
                            settings,
                            shift,
                            close_to_deg,
                            move=move,
                            chair_dir=chair_back_dir,
                            quiet=chair_back is None,
                        )
                except pl.StartNotClear as e:
                    # the hand starts inside the door (or its handle) as planned with this move: the door moves with
                    # the wheelchair, so another move may clear it -- only the chair's own layers rule every move out.
                    # With no boxes named (the planner's explanation can fail), the other moves are tried: a start
                    # that is really blocked fails each of them after one plan (plan_close)
                    if e.blocking() and not e.only_fridge():
                        raise
                    motion, info = None, str(e)
                if motion is not None and move and not moved_already:
                    # 11-12: a dry run found 20 cm back with this move's plan (the arm held while the door sweeps
                    # past), then the execute (chair_moved: move 0, the door where the move put it, from the arm)
                    # refused twice from the identical pose -- two different searches. The executed close
                    # (chair_moved, or drive_base's re-plan after driving) makes the after-move plan, so a move is
                    # only offered if that plans too.
                    try:  # the push start this move's plan took, first
                        after, after_info = _plan_after_move(
                            planner,
                            door,
                            st,
                            settings,
                            shift,
                            close_to_deg,
                            chair_back_dir,
                            chair_back is None,
                            _pick(info, move),
                        )
                    except pl.StartNotClear as e:
                        after, after_info = None, str(e)
                    if after is None:
                        motion, info = None, f"plans during the move, but not once the chair has moved: {after_info}"
                timed.append((move, time.monotonic() - t_move, motion is not None))
                if motion is not None:
                    found = (motion, info)
                    chair_back = move
                    break
                why = info
                LAST_MOVE_WHY.append((move, str(why)))
                if move == 0:
                    say(f"  without a wheelchair move: {why}")
        except pl.OverBudget as e:
            out_of_time = e
        finally:
            planner.deadline = previous_deadline
            spent["plan search"] = time.monotonic() - t_search
        if len(all_moves) > 1:  # where the search's time went, for the logs
            say(
                f"  wheelchair moves tried ({time.monotonic() - t_search:.1f} s): "
                + ", ".join(f"{m * 100:+.0f} cm {t:.1f} s{' (plans)' if ok else ''}" for m, t, ok in timed)
            )
        if found is None:
            _say_tried()
            if out_of_time is not None:
                done = [m for m, _, _ in timed]
                raise pl.OverBudget(
                    f"no close plan within the {CLOSE_PLAN_S:.0f} s limit (close_plan_s): "
                    + (
                        f"wheelchair moves tried: {', '.join(f'{m * 100:+.0f} cm' for m in done)}; "
                        if len(all_moves) > 1 and done
                        else ""
                    )
                    + (f"last: {why}" if why else "no push start had finished planning")
                    + " -- refusing, nothing moved."
                )
            if len(all_moves) > 1:
                lo, hi = min(all_moves), max(all_moves)
                raise Refused(
                    f"no wheelchair move from {-lo * 100:.0f} cm forward to {hi * 100:.0f} cm back lets the "
                    f"close plan (last: {why})"
                    + (
                        f"; {len(skipped)} left out, where every door the close plan library recorded near refused"
                        if skipped
                        else ""
                    )
                    + " -- refusing."
                )
            raise Refused(f"the close doesn't plan with the wheelchair moved {how_moved(chair_back)}: {why}")
        motion, info = found
        if len(all_moves) > 1:
            say(
                f"wheelchair move for the close: {how_moved(chair_back)} ("
                + (
                    "the first that plans, in the close plan library's order)"
                    if list(moves) != list(all_moves)
                    else "the smallest that plans)"
                )
            )
            dc.save_door_geometry(close_chair_back=chair_back)
        dc.save_door_geometry(close_pick=_pick(info, chair_back))  # the execute after this dry run tries it first
        LAST_CHAIR_BACK = chair_back
        LAST_INFO = {
            k: info.get(k)
            for k in ("radius", "z", "yaw", "pitch", "start_deg", "d_end", "via", "edge", "z_rel", "retreat", "deg0")
        }
        if info.get("model") is not None:  # the door as the plan saw it (moved): the close plan library's key
            from .close_library import door_key

            LAST_INFO["door_key"] = list(door_key(info["model"].door, info["deg0"]))
        say(f"  planning: {planner.summary()}")
        if not execute:
            say(
                "(plan only: planned as if the wheelchair has already moved"
                + (
                    f"; with execute true and drive_base the base drives it {how_moved(chair_back)} first)"
                    if drive_chair is not None and chair_back
                    else ")"
                )
            )
            return True
        driven = False
        if chair_back and not chair_moved:
            if drive_chair is None:
                raise Refused(
                    f"{move_chair(chair_back)}, then send this goal again with chair_moved true. If it is still back "
                    "from the last close, leave it."
                )
            say_still(t_goal, spent, "the base drives")
            say(f"\n>>> drive_base: driving the wheelchair {how_moved(chair_back)} for the close")
            moved = drive_chair(chair_back)  # within the base_tolerance of chair_back, or it raises
            driven = True
            shift = np.asarray(chair_back_dir, float) * moved
            say(f"the close planned again against the door shifted by the {moved * 100:.1f} cm the base moved")
            planner.search()  # a new search: the drive doesn't count against it
            previous_deadline = planner.deadline  # under close_plan_s too, as the search before the drive
            if CLOSE_PLAN_S:
                limit = time.monotonic() + CLOSE_PLAN_S
                planner.deadline = limit if previous_deadline is None else min(previous_deadline, limit)
            try:
                motion, info = _plan_after_move(  # the push start the plan before the drive took, first
                    planner,
                    door,
                    ai.get_state(),
                    settings,
                    shift,
                    close_to_deg,
                    chair_back_dir,
                    False,
                    _pick(info, 0.0),
                )
            except pl.OverBudget as e:
                raise Refused(
                    f"after the wheelchair move the close didn't re-plan within the {CLOSE_PLAN_S:.0f} s limit "
                    f"(close_plan_s): {e} -- the arm holds."
                ) from e
            finally:
                planner.deadline = previous_deadline
            if motion is None:
                raise Refused(f"after the wheelchair move the close no longer plans ({info}) -- the arm holds.")
            say(f"  re-planning: {planner.summary()}")
        if LAST_STRATEGY == FLICK:  # the push leg only: the same path, at the flick's speed
            set_flick(motion, flick_scale(speed))
        planner.join(motion, info["model"].cabinet())
        if holding(settings):  # the container stays upright: never tilted
            tilt = max_tilt_deg(planner.fk, motion.joined.q, st["ee_pos"][3:7])
            say(f"hand tilt over the whole close: at most {tilt:.1f} deg (limit {F.CLOSE_MAX_TILT_DEG:.0f})")
            if tilt > F.CLOSE_MAX_TILT_DEG:
                raise Refused("the hand would tilt -- refusing, arm untouched.")
        if not driven:
            say_still(t_goal, spent, "the arm moves")
        with pushing():
            ok = planner.run(motion, "close")
        if ok:
            save_door_geometry(door_open_deg=float(close_to_deg))
            say(
                f"door left at ~{close_to_deg:.0f} deg to swing shut. "
                + ("The base stays where it drove: drive" if driven else "Move")
                + " the wheelchair forward again before the next open (it detects the door afresh)."
            )
        else:
            LAST_STOP = stopped_where(ai.get_state(), motion, info, planner.fk, close_to_deg)
            if LAST_STOP["phase"] == "back-out":  # the push was done: a close sent again has nothing left to push
                save_door_geometry(door_open_deg=float(close_to_deg))
            say(f"  the close stopped {LAST_STOP['text']}")
        return ok

    ok = logged_run("close", ai, log_args or {}, speed, task)
    say(f"\nCLOSE {'OK' if ok else 'STOPPED'}{'' if execute else ' (dry run)'}")
    return ok
