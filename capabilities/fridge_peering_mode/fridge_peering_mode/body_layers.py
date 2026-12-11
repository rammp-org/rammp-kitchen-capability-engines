"""The chair's seat and its user, as cuRobo plans around them, for checks the sim makes itself (the
approach's corridor check: approach.corridor, approach.fold_check, approach.corridor_back).

Where the boxes come from. cuRobo composes the robot's config layers into every world (RAMMP-CuRobo
planner.py: "Config layer seat: 18 boxes ..."). On gen_1_5 they are rammp-deployments'
december_2026/config/robots/gen_1_5/curobo/layer_mebot_{seat,person}.yaml, listed in that
directory's planner.yaml (`layers:`), which the planner reads through config/robots/current. The
planner serves no query for its world (RAMMP-CuRobo#75), so the files are copied into this package
by `make sync-chair` (chair/SOURCE records the commit), as door_common and place_container do.

The files are in arm_mount and UNPADDED: the planner grows every box by world_padding (0.02 m),
the `padding_assumed_m` each layer states. load_boxes() pads them the same way, so a box here is the
volume cuRobo keeps its arm's spheres out of. (gen_1_5's armrest is written 0.02 m smaller than the
pad measured on 12-01, so padded it is the true pad, [[-0.512, -0.060, 0.313], [-0.142, 0.045,
0.353]]: RAMMP-CuRobo#76.)

    load_boxes(layer_dir, layers)  the boxes, padded, in arm_mount: (name, centre, half extents)
    clear_of_body(joint_path, sim, margin_m)
                                   every waypoint's least distance from any arm link (the gripper
                                   open, its widest) to any box: (ok, min_dist, link, box)
    check_path(joint_path, sim)    the approach's and the grab's rule for every move (move_guard):
                                   the whole path, its free-spinning joints stepping the short
                                   way from point to point as the driver turns them (unwrap),
                                   densified to DENSE_STEP_RAD, at least
                                   SEAT_CLEAR_M from the padded seat and PERSON_CLEAR_M from the
                                   person's boxes as the layer writes them (unpadded), and
                                   forearm_need from the user's forearm on the armrest
                                   (forearm_boxes: approach_forearm_box_m)

The arm's base and shoulder links are not checked (door_common's rule): they can't leave where
they are, and the seat was carved around cuRobo's spheres of them, not these meshes, so they could
read as in a box at every joint state. The links from the half arm out, the bracelet and the
gripper are.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

LAYER_DIR = Path(__file__).parent / "chair"  # copied by `make sync-chair` (chair/SOURCE)
LAYERS = ("seat", "person")  # gen_1_5 planner.yaml `layers:` (platform: under_seat covers it)
QUERY_SLACK_M = 0.10  # distances are looked for this far past the margin (for the reported min)
# every approach and grab move (chair 12-08, a move "really close to Chris's space"): the arm at
# least this far from the person's boxes as written (unpadded: home is 10.6 cm from the lap, 8.6
# from it padded) and from the padded seat as cuRobo keeps it
PERSON_CLEAR_M = 0.10
SEAT_CLEAR_M = 0.01
# the user's near forearm and hand on the armrest pad (cuRobo's person layer has no arms; twin
# 12-08 chair repro: the elbow passed 2.5 cm over it on the line out and its reverse): every move
# keeps FOREARM_GOAL_MIN_M (approach_forearm_goal_min_m, the one knob) off it, and so ends no
# nearer; a move that starts nearer (where the arm is, which the user has accepted) comes no nearer
# than its start less FOREARM_SLACK_M. No other allowance: a near goal makes none of its own
# (64df8af's look-at candidate 5, 1.9 cm off, passed under a nearer-END rule), and a look-at
# further off never makes later moves harder (twin a11a104: a look-at 8.2 cm off made its elbow-up
# paths to the intermediate need 7.7 cm, and the approach was refused at 7.5)
FOREARM_SLACK_M = 0.005
FOREARM_GOAL_MIN_M = 0.045
DENSE_STEP_RAD = math.radians(3.0)  # ~1 inch arm travel: thin dense paths & densify sparse jumps
THIN_STEP_RAD = math.radians(2.5)  # consecutive points closer than this are thinned (ends kept)
# J1/J3/J5/J7 spin freely, and the driver takes every commanded step on them the short way round
# (capability_engine.sim's note: 09-29 hardware test); a step this near half a turn has no clear
# direction, so a path with one is refused (= sim.MAX_CONTINUOUS_DELTA_DEG)
CONTINUOUS = (0, 2, 4, 6)
MAX_CONTINUOUS_STEP_RAD = math.radians(170.0)


class Box(NamedTuple):
    name: str  # "<layer>/<obstacle>"
    centre: tuple  # (x, y, z) m in arm_mount
    half: tuple  # half extents, padded, m


def load_boxes(layer_dir=None, layers=LAYERS, padded=True) -> tuple:
    """The layers' boxes in arm_mount, each grown by its layer's padding_assumed_m (as cuRobo pads
    it; `padded` False: as written). Raises (OSError, KeyError, ValueError) on a missing,
    unreadable or empty layer: no boxes must never mean no check."""
    import yaml

    d = LAYER_DIR if layer_dir is None else Path(layer_dir)
    boxes = []
    for layer in layers:
        data = yaml.safe_load((d / f"layer_mebot_{layer}.yaml").read_text())
        if data.get("meta", {}).get("frame", "arm_mount") != "arm_mount":
            raise ValueError(f"layer {layer}: frame {data['meta']['frame']!r}, not arm_mount")
        pad = float(data["meta"]["padding_assumed_m"]) if padded else 0.0
        obstacles = data.get("obstacles") or []
        if not obstacles:
            raise ValueError(f"layer {layer} in {d} has no boxes")
        for o in obstacles:
            half = tuple(float(v) / 2 + pad for v in o["dims"])
            boxes.append(Box(f"{layer}/{o['name']}", tuple(float(v) for v in o["position"]), half))
    return tuple(boxes)


def source(layer_dir=None) -> str:
    """Where the copied layers came from (chair/SOURCE: repo@commit:path), for the log."""
    d = LAYER_DIR if layer_dir is None else Path(layer_dir)
    try:
        return (d / "SOURCE").read_text().strip()
    except OSError:
        return f"{d} (no SOURCE)"


_DEFAULT: tuple | None = None
_BODIES: dict = {}  # (physics client, robot, boxes) -> [(body id, box name)]


def _default_boxes() -> tuple:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = load_boxes()
    return _DEFAULT


def _bodies(scene, rb, boxes):
    """The boxes as static bodies in the sim, made once per physics client (the arm's base pose is
    arm_mount, so a box goes where scene.robot_base_pose puts it)."""
    import pybullet as pb

    key = (rb.physics_client_id, rb.robot_id, boxes)
    if key not in _BODIES:
        c, base = rb.physics_client_id, scene.robot_base_pose
        made = []
        for b in boxes:
            pos, orn = pb.multiplyTransforms(
                list(base.position), list(base.orientation), list(b.centre), [0, 0, 0, 1]
            )
            shape = pb.createCollisionShape(
                pb.GEOM_BOX, halfExtents=list(b.half), physicsClientId=c
            )
            body = pb.createMultiBody(
                0, shape, basePosition=pos, baseOrientation=orn, physicsClientId=c
            )
            made.append((body, b.name))
        _BODIES[key] = made
    return _BODIES[key]


def forget(sim_pair=None) -> None:
    """Drop the bodies made in `sim_pair`'s client (all clients if None): after
    sim.reset_for_tests() or before the sim is rebuilt."""
    import pybullet as pb

    for key in list(_BODIES):
        if sim_pair is None or key[0] == sim_pair[1].physics_client_id:
            for body, _ in _BODIES.pop(key):
                try:
                    pb.removeBody(body, physicsClientId=key[0])
                except Exception:  # noqa: BLE001 -- the client may be gone
                    pass


def clear_of_body(joint_path, sim, margin_m: float, boxes=None, checkpoint=None):
    """(ok, min_dist, link, box) over every waypoint of `joint_path` (arm joints, rad, one row per
    waypoint): the least distance from any arm link past the shoulder (the gripper open) to any of
    the padded seat and person boxes. ok: min_dist >= margin_m. `sim` is (scene, rb), as
    capability_engine.sim.make_sim() returns it. min_dist is negative inside a box; math.inf (link
    and box "") when nothing is within margin_m + QUERY_SLACK_M. The arm is left at the last
    waypoint."""
    import pybullet as pb

    from capability_engine import sim as cs

    scene, rb = sim
    boxes = _default_boxes() if boxes is None else tuple(boxes)
    bodies = _bodies(scene, rb, boxes)
    c, robot = rb.physics_client_id, rb.robot_id
    fixed = {-1, *range(cs.ARM[0] + 1)}  # the root, the links before joint 1, the shoulder
    for jj in cs.FINGER_JOINTS:
        pb.resetJointState(robot, jj, cs.FINGERTIP_OPEN_RAD, physicsClientId=c)
    query = float(margin_m) + QUERY_SLACK_M
    best, link_i, where = math.inf, None, ""
    for i, q in enumerate(np.atleast_2d(np.asarray(joint_path, dtype=float))):
        if checkpoint is not None and i % 5 == 0:
            checkpoint()
        for j, jj in enumerate(cs.ARM):
            pb.resetJointState(robot, jj, float(q[j]), physicsClientId=c)
        for body, name in bodies:
            for pt in pb.getClosestPoints(robot, body, query, physicsClientId=c):
                if pt[3] not in fixed and pt[8] < best:
                    best, link_i, where = float(pt[8]), pt[3], name
    link = "" if link_i is None else pb.getJointInfo(robot, link_i, physicsClientId=c)[12].decode()
    return best >= margin_m, best, link, where


class PathCheck(NamedTuple):
    ok: bool
    why: str  # '' when ok
    person_m: float  # the least distance to the person's boxes (unpadded) along the path
    person_at: str  # "<link> vs <box>"
    seat_m: float  # ... to the padded seat
    seat_at: str
    points: int  # waypoints checked (densified)
    forearm_m: float = math.inf  # ... to the user's forearm and hand (forearm_boxes)
    forearm_at: str = ""
    forearm_need: float = 0.0  # what this path needed from it (forearm_need)
    forearm_end_m: float = math.inf  # the path's end's distance to the forearm


def forearm_boxes(flat) -> tuple:
    """approach_forearm_box_m (centre x, y, z and size x, y, z per box, m, arm_mount) as Boxes,
    as written (no padding: the clearance is the margin). Raises ValueError when empty or not a
    multiple of 6 numbers: no box must never mean no check."""
    v = [float(x) for x in flat]
    if not v or len(v) % 6:
        raise ValueError(f"approach_forearm_box_m needs 6 numbers per box, got {len(v)}")
    out = []
    for k in range(0, len(v), 6):
        c, size = v[k : k + 3], v[k + 3 : k + 6]
        if min(size) <= 0.0:
            raise ValueError(f"approach_forearm_box_m: box {k // 6} has a size <= 0")
        out.append(Box(f"forearm/{k // 6}", tuple(c), tuple(x / 2 for x in size)))
    return tuple(out)


def forearm_need(d_start: float, goal_m: float = FOREARM_GOAL_MIN_M) -> float:
    """The least distance a move may come to the forearm (the module's note): goal_m, or for a move
    starting nearer than that, its start's distance less FOREARM_SLACK_M."""
    return goal_m if d_start >= goal_m else max(0.0, d_start - FOREARM_SLACK_M)


def forearm_goal_ok(d_goal: float, goal_m: float = FOREARM_GOAL_MIN_M) -> bool:
    """A goal (a pose a move is planned to) this far from the forearm may be chosen: goal_m off."""
    return d_goal >= goal_m


def unwrap(joint_path) -> np.ndarray:
    """The path with each continuous joint stepping the short way from the point before, as the
    driver runs it (twin 12-08, c904d3b: a line predicted J3 ending at +3.0149 for -3.2683, and the
    check interpolated +330 deg through the person, 14 cm into its boxes)."""
    q = np.atleast_2d(np.asarray(joint_path, dtype=float)).copy()
    c = list(CONTINUOUS)
    d = np.diff(q[:, c], axis=0)
    d = (d + math.pi) % (2 * math.pi) - math.pi
    q[1:, c] = q[0, c] + np.cumsum(d, axis=0)
    return q


def largest_continuous_step(joint_path) -> float:
    """The largest short-way step (rad) of a continuous joint between two points of the path."""
    q = np.atleast_2d(np.asarray(joint_path, dtype=float))
    if len(q) < 2:
        return 0.0
    d = np.diff(q[:, list(CONTINUOUS)], axis=0)
    return float(np.max(np.abs((d + math.pi) % (2 * math.pi) - math.pi)))


def densify(joint_path, max_step_rad: float = DENSE_STEP_RAD) -> np.ndarray:
    """The path (unwrapped: unwrap) with waypoints added so no joint moves more than max_step_rad
    between two."""
    q = unwrap(joint_path)
    out = [q[0]]
    for a, b in zip(q[:-1], q[1:], strict=True):
        n = max(1, int(math.ceil(float(np.max(np.abs(b - a))) / max_step_rad)))
        out += [a + (b - a) * (k / n) for k in range(1, n + 1)]
    return np.asarray(out)


def sample_path(
    joint_path,
    min_step_rad: float = THIN_STEP_RAD,
    max_step_rad: float = DENSE_STEP_RAD,
) -> np.ndarray:
    """Unwrap `joint_path`, thin redundant 50 Hz ticks closer than `min_step_rad` (~1 inch of arm
    travel, always keeping endpoints and per-joint turning points), and densify any sparse
    segment > `max_step_rad`."""
    q = unwrap(joint_path)
    if len(q) <= 2:
        return densify(q, max_step_rad=max_step_rad)
    kept = [q[0]]
    for i in range(1, len(q) - 1):
        pt = q[i]
        d_prev = pt - q[i - 1]
        d_next = q[i + 1] - pt
        is_turn = bool(np.any(d_prev * d_next < 0.0))
        if is_turn or float(np.max(np.abs(pt - kept[-1]))) >= min_step_rad:
            kept.append(pt)
    kept.append(q[-1])
    return densify(np.asarray(kept), max_step_rad=max_step_rad)


_SPHERE_SKIP_LINKS = frozenset({"arm_base_link", "arm_shoulder_link"})


class SphereBodyChecker:
    """Vectorized NumPy FK + cuRobo link-sphere distance checker against axis-aligned body boxes.
    Runs ~200-400x faster than PyBullet (~1-2 ms per 35-pt trajectory) with zero GIL/lock
    contention. Because cuRobo's spheres (with +5 mm buffer) conservatively wrap the real arm
    meshes, any path passing this check is guaranteed clear of the exact meshes."""

    def __init__(self, urdf: str, buffer_m: float = 0.005):
        from .pre_grasp import SPHERES, LinkFK

        self._fk = LinkFK(urdf)
        self._buf = float(buffer_m)
        self._link_pts: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._links: list[str] = []
        known_links = {"arm_mount"} | {child for _, child, *_ in self._fk.joints}
        for link, ss in SPHERES.items():
            if link in _SPHERE_SKIP_LINKS or link not in known_links:
                continue
            pts = np.array([[x, y, z] for x, y, z, _ in ss], dtype=float)
            rs = np.array([r + self._buf for _, _, _, r in ss], dtype=float)
            self._link_pts.append((link, pts, rs))
            self._links.extend([link] * len(ss))
        # Precompute skew-symmetric matrices for batched Rodrigues rotations
        self._joints = []
        for parent, child, xyz, R, axis, index in self._fk.joints:
            if index is not None:
                ax = axis / max(float(np.linalg.norm(axis)), 1e-12)
                kx, ky, kz = ax
                K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=float)
                K2 = K @ K
            else:
                K = K2 = None
            self._joints.append((parent, child, xyz, R, index, K, K2))

    def _spheres_world(self, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        N = Q.shape[0]
        I3 = np.eye(3, dtype=float)
        poses = {
            "arm_mount": (np.zeros((N, 3), dtype=float), np.broadcast_to(I3, (N, 3, 3)).copy())
        }
        for parent, child, xyz, R, index, K, K2 in self._joints:
            p, Rp = poses[parent]
            Rc = Rp @ R
            if index is not None:
                th = Q[:, index]
                c, s = np.cos(th), np.sin(th)
                Rj = I3[None] + s[:, None, None] * K[None] + (1.0 - c)[:, None, None] * K2[None]
                Rc = Rc @ Rj
            poses[child] = (p + np.einsum("nij,j->ni", Rp, xyz), Rc)
        centers, radii = [], []
        for link, pts, rs in self._link_pts:
            if link not in poses:
                continue
            p, R = poses[link]
            centers.append(p[:, None, :] + np.einsum("nij,kj->nki", R, pts))
            radii.append(rs)
        return np.concatenate(centers, axis=1), np.concatenate(radii, axis=0)

    def _min_dist(self, C: np.ndarray, R_s: np.ndarray, boxes) -> tuple[float, str, str]:
        if not boxes:
            return math.inf, "", ""
        bc = np.array([b.centre for b in boxes], dtype=float)
        bh = np.array([b.half for b in boxes], dtype=float)
        d = np.abs(C[:, :, None, :] - bc[None, None, :, :]) - bh[None, None, :, :]
        out = np.linalg.norm(np.maximum(d, 0.0), axis=-1)
        ins = np.minimum(np.max(d, axis=-1), 0.0)
        dist = out + ins - R_s[None, :, None]
        idx = np.unravel_index(int(np.argmin(dist)), dist.shape)
        return float(dist[idx]), self._links[idx[1]], boxes[idx[2]].name

    def _per_knot_min(self, C: np.ndarray, R_s: np.ndarray, boxes) -> np.ndarray:
        if not boxes:
            return np.full(C.shape[0], math.inf, dtype=float)
        bc = np.array([b.centre for b in boxes], dtype=float)
        bh = np.array([b.half for b in boxes], dtype=float)
        d = np.abs(C[:, :, None, :] - bc[None, None, :, :]) - bh[None, None, :, :]
        out = np.linalg.norm(np.maximum(d, 0.0), axis=-1)
        ins = np.minimum(np.max(d, axis=-1), 0.0)
        dist = out + ins - R_s[None, :, None]
        return np.min(dist, axis=(1, 2))

    def knot_clearances(self, q_knots, boxes=None, forearm=()) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized (person_m, forearm_m) arrays of length N for all knots in one ~1.5 ms pass."""
        q = np.atleast_2d(np.asarray(q_knots, dtype=float))
        _, person = seat_and_person() if boxes is None else boxes
        C, R_s = self._spheres_world(q)
        return self._per_knot_min(C, R_s, person), self._per_knot_min(C, R_s, forearm)

    def check_path(
        self,
        joint_path,
        person_m: float = PERSON_CLEAR_M,
        seat_m: float = SEAT_CLEAR_M,
        boxes=None,
        forearm=(),
        forearm_goal_m: float = FOREARM_GOAL_MIN_M,
    ) -> PathCheck:
        seat, person = seat_and_person() if boxes is None else boxes
        jump = largest_continuous_step(joint_path)
        q = sample_path(joint_path)
        C, R_s = self._spheres_world(q)
        d_p, l_p, b_p = self._min_dist(C, R_s, person)
        d_s, l_s, b_s = self._min_dist(C, R_s, seat)
        d_f, at_f, need_f, d0, d1 = math.inf, "", 0.0, math.inf, math.inf
        if forearm:
            d_f, l_f, b_f = self._min_dist(C, R_s, forearm)
            at_f = f"{l_f} vs {b_f}"
            d0 = self._min_dist(C[:1], R_s, forearm)[0]
            d1 = self._min_dist(C[-1:], R_s, forearm)[0]
            need_f = forearm_need(d0, forearm_goal_m)
        return _build_path_check(
            jump,
            len(q),
            person_m,
            seat_m,
            forearm_goal_m,
            d_p,
            l_p,
            b_p,
            d_s,
            l_s,
            b_s,
            d_f,
            at_f,
            need_f,
            d0,
            d1,
        )


def _build_path_check(
    jump,
    n_pts,
    person_m,
    seat_m,
    forearm_goal_m,
    d_p,
    l_p,
    b_p,
    d_s,
    l_s,
    b_s,
    d_f,
    at_f,
    need_f,
    d0,
    d1,
) -> PathCheck:
    why = []
    if jump > MAX_CONTINUOUS_STEP_RAD:
        why.append(
            f"a free-spinning joint steps {math.degrees(jump):.0f} deg between two points (which "
            f"way the driver turns it is not clear)"
        )
    if d_f < need_f:
        floor = (
            f"approach_forearm_goal_min_m {forearm_goal_m * 100:.1f}"
            if need_f >= forearm_goal_m
            else f"its start's {d0 * 100:.1f} less {FOREARM_SLACK_M * 1000:.0f} mm"
        )
        why.append(
            f"{at_f.split(' vs ')[0]} {d_f * 100:.1f} cm from the user's forearm (needs "
            f"{need_f * 100:.1f} cm: {floor})"
        )
    if d_p < person_m:
        why.append(f"{l_p} {d_p * 100:.1f} cm from {b_p} (needs {person_m * 100:.0f} cm)")
    if d_s < seat_m:
        why.append(f"{l_s} {d_s * 100:.1f} cm from {b_s} (padded, needs {seat_m * 100:.0f} cm)")
    return PathCheck(
        not why,
        "; ".join(why),
        d_p,
        f"{l_p} vs {b_p}",
        d_s,
        f"{l_s} vs {b_s}",
        n_pts,
        d_f,
        at_f,
        need_f,
        d1,
    )


_SPLIT: dict = {}


def seat_and_person(layer_dir=None):
    """(seat boxes padded, person boxes as written), read once."""
    key = layer_dir
    if key not in _SPLIT:
        _SPLIT[key] = (
            load_boxes(layer_dir, ("seat",)),
            load_boxes(layer_dir, ("person",), padded=False),
        )
    return _SPLIT[key]


def check_path(
    joint_path,
    sim,
    person_m: float = PERSON_CLEAR_M,
    seat_m: float = SEAT_CLEAR_M,
    boxes=None,
    forearm=(),
    forearm_goal_m: float = FOREARM_GOAL_MIN_M,
    checkpoint=None,
) -> PathCheck:
    """The whole `joint_path` (densified) against the padded seat (at least seat_m), the person's
    unpadded boxes (at least person_m) and the user's forearm (`forearm`, forearm_boxes: at least
    forearm_need). `boxes`: (seat, person) to use instead of the package's layers. Raises when the
    layers can't be read (no boxes is never no check)."""
    if checkpoint is not None:
        checkpoint()
    seat, person = seat_and_person() if boxes is None else boxes
    jump = largest_continuous_step(joint_path)
    q = sample_path(joint_path)
    kw = {} if checkpoint is None else {"checkpoint": checkpoint}
    _, d_p, l_p, b_p = clear_of_body(q, sim, person_m, person, **kw)
    _, d_s, l_s, b_s = clear_of_body(q, sim, seat_m, seat, **kw)
    d_f, at_f, need_f, d0, d1 = math.inf, "", 0.0, math.inf, math.inf
    if forearm:
        _, d_f, l_f, b_f = clear_of_body(q, sim, forearm_goal_m, forearm, **kw)
        at_f = f"{l_f} vs {b_f}"
        d0 = clear_of_body(q[:1], sim, forearm_goal_m, forearm, **kw)[1]
        d1 = clear_of_body(q[-1:], sim, forearm_goal_m, forearm, **kw)[1]
        need_f = forearm_need(d0, forearm_goal_m)
    return _build_path_check(
        jump,
        len(q),
        person_m,
        seat_m,
        forearm_goal_m,
        d_p,
        l_p,
        b_p,
        d_s,
        l_s,
        b_s,
        d_f,
        at_f,
        need_f,
        d0,
        d1,
    )
