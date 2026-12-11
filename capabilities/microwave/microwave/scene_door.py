"""The close's door from the orchestrator's world state: the microwave the person tapped, as perception tracks it.

The world state's record of the microwave (`objects[<instance id>]`) carries `last_pose`: odom3d's 3D box for it,
gravity-aligned, its centre and its turn about up, in the scene camera's optical frame (odom3d re-projects every
tracked object into each camera frame from wheel odometry, so it follows the chair), and `last_seen`. The close reads
it fresh, through the orchestrator's get_world_state, right before it plans: wherever the chair has driven since the
open, the box is where the microwave is now. No door file.

From the box to the door (`door_from_box`), in arm_mount:

* the box's front: of its two level axes, the one pointing most toward the arm (`out`);
* the handle (the closed door's): BOX_HANDLE_M from the box's centre, along the front (`right` = up x out) and out of
  it, and BOX_HANDLE_Z_M above the centre; the closed door's outward normal: `out` turned BOX_DOOR_YAW_DEG. Measured on
  odom3d's boxes with the door OPEN (an open door counts as part of the object, so its box differs from the closed
  door's) against the door each open measured with the wrist camera (the 12-08 to 12-10 opens: data/mw_scene_door);
* the rest of the door is this microwave's own shape, from the door files on record (medians): the hinge's pivot
  DOOR_PIVOT_M from the handle, the door's front face DOOR_FACE_M in front of the pivot, the door's top and bottom
  DOOR_Z_M from the handle's height. The door files themselves scatter by 2-3 cm on the hinge side (the open's hinge
  estimate), so this side of the door is no better known than in a door file;
* how far it is open: what the push-open leaves it at, taken, not measured (OPEN_DEG).

Then one look with the scene camera's depth (`refine`): the microwave's right side wall, a vertical plane where the
box says it is, which the scene camera (right of the arm) sees square on. It fixes the door's heading, its place along
the front and how far out it is (WALL_*): leave-one-out over the opens, 0.8 cm, 0.3 cm and 1.5 deg RMS against the
box's 1.5 cm, 0.9 cm and 2.8 deg. When the wall isn't found, or puts the door far from the box (WALL_AGREE), the box's
door is used. The close's plan doesn't widen its clearances for either: it plans on this door as it did on the door
file's.

Then, right before the close plans, the wrist camera's look (`front_face`; the empty hand from the driver's home,
close_door.PEER_JOINTS_DEG): the microwave's front frame round the cavity's opening, the face the door shuts against,
a vertical plane square to the door inside its span (not the control panel right of the handle). It sets how deep
the closed door is (along its normal), which decides where the sweep ends and the seat meets the door: 12-11 on the
arm (three closes, no side wall in the scene camera's view) the box's door sat 2.2-4.2 cm in front of where the hand
met the door; the frame plane sat 5.1-6.0 cm behind it, a spread of 0.9 cm against the box's 2.0 cm. Its heading
and its place along the front stay the box's (or the wall's). The push itself tolerates the door 5 cm off along its
normal either way (close_door.SEAT_EXTRA_M, SEAT_HOLD_S, SWEEP_WATCH_M).
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

# odom3d's box (door open) -> the closed door's handle: along the front (right of someone facing the microwave), out
# of the box's centre toward the arm, and the door's outward normal turned from the box's front (deg, CCW from above)
BOX_HANDLE_M = (0.059, 0.170)
BOX_DOOR_YAW_DEG = -12.1
BOX_HANDLE_Z_M = 0.003
# this microwave's door from its handle (the closed door's frame: e along the door from the hinge to the handle, n out
# of it): the hinge's pivot, and the door's bottom and top from the handle's height
DOOR_PIVOT_M = (-0.332, -0.043)  # along e, along n
DOOR_Z_M = (-0.077, 0.122)
DOOR_FACE_M = 0.011  # the closed door's front face in front of the pivot (door_frame's `face`; door_mid's)
# the wrist camera's look (front_face): the plane of the microwave's front frame round the cavity, WRIST_BEHIND_FACE_M
# behind the closed door's front face as door_frame has it (door_mid): 12-11, three closes from home, the frame plane
# 5.1, 5.4 and 6.0 cm behind where the hand's side (close_door.HAND_HALF_M out from the tool) met the door
WRIST_BEHIND_FACE_M = 0.005
WRIST_SPAN_M = (-0.30, -0.04)  # looked for along the door from its handle (toward the hinge: negative), the door's span
# ... this far behind the box door's front face (in front: negative): the box's door 5 cm off either way ...
WRIST_DEPTH_M = (-0.10, 0.15)
WRIST_TURN_DEG = 20.0  # ... square to its normal within this ...
WRIST_MIN_POINTS = 300  # ... with this many points on it (the three closes: 1100-1500)
WRIST_TOL_M = 0.006
OPEN_DEG = 100.0  # the push-open's opening (98-101 deg in every open on record), taken, not measured
FRESH_S = 3.0  # a world-state pose last seen longer ago than this is not used (the arm in front of the microwave ...)
SAMPLES = 5  # fresh poses (distinct last_seen) taken for one door, their median ...
SAMPLE_WINDOW_S = 2.0  # ... within this long
CLASS = "microwave"
# the scene camera's depth (one look, the close's): the microwave's right side wall (to the right of someone facing it;
# the scene camera, right of the arm, sees it square on) as a vertical plane. From it, in its own frame (its normal
# toward the right, and the door's outward normal that plane implies), the closed door's handle sits WALL_HANDLE_M
# (along the wall's normal, out) from the wall and from its front end, and the door's normal is turned WALL_DOOR_YAW_DEG
# from the wall's. Measured as BOX_* were (data/mw_scene_door, refine.py): leave-one-out over the seven opens with the
# door at ~100 deg, 0.8 cm along the front, 0.3 cm out and 1.5 deg RMS (worst 1.3 cm, 0.6 cm, 3.0 deg), against the
# box's 1.5 cm, 0.9 cm and 2.8 deg (worst 2.6 cm, 1.7 cm, 5.2 deg).
WALL_HANDLE_M = (-0.1151, -0.0433)
WALL_DOOR_YAW_DEG = 1.63
WALL_FROM_HANDLE_M = (0.03, 0.30)  # where the wall is looked for: right of the box's handle by this much ...
WALL_TURN_DEG = 20.0  # ... square to the box's front within this
WALL_MIN_DEPTH_M = 0.15  # the wall's run front to back, at least
WALL_MIN_POINTS = 500
WALL_TOL_M = 0.012  # a point on the wall: within this of its plane
WALL_AGREE = (0.08, 10.0)  # the wall's door against the box's: further than this (m, deg) and the box's is kept
DEPTH_RANGE_M = (0.2, 2.0)
# the mock's microwave (no world state to read): the 12-10 05:00 open's box with the door open (arm_mount: centre, and
# the turn of its front about up), the chair where that open stood
MOCK_BOX = ((0.8942, -0.0668, 0.3326), -171.03)


class NoMicrowave(Exception):
    """No usable microwave in the world state: the message says why."""


def _level(v) -> np.ndarray:
    v = np.array([v[0], v[1]], float)
    return v / np.linalg.norm(v)


def front(c, R) -> np.ndarray:
    """The box's front (level unit vector, arm_mount): of its two level axes, signed, the one pointing most from its
    centre `c` toward the arm's base."""
    R = np.asarray(R, float).reshape(3, 3)
    to = -np.asarray(c, float)[:2]
    best = None
    for i in range(3):
        a = R[:, i]
        if abs(a[2]) > 0.5:
            continue  # the vertical axis
        lv = _level(a)
        for s in (1.0, -1.0):
            score = float(s * lv @ to)
            if best is None or score > best[0]:
                best = (score, s * lv)
    if best is None:
        raise NoMicrowave("the microwave's box has no level axis")
    return best[1]


def door_from_box(c, R, open_deg=OPEN_DEG, source="") -> dict:
    """The close's door (door_frame's fields, arm_mount) from odom3d's box: centre `c` (3), rotation `R` (3x3)."""
    c = np.asarray(c, float)
    out = front(c, R)
    right = np.array([-out[1], out[0]])  # up x out
    h = c[:2] + BOX_HANDLE_M[0] * right + BOX_HANDLE_M[1] * out
    t = math.radians(BOX_DOOR_YAW_DEG)
    n = np.array([math.cos(t) * out[0] - math.sin(t) * out[1], math.sin(t) * out[0] + math.cos(t) * out[1]])
    e = np.array([-n[1], n[0]])  # along the closed door from the hinge to the handle (up x n)
    hz = float(c[2] + BOX_HANDLE_Z_M)
    pivot = h + DOOR_PIVOT_M[0] * e + DOOR_PIVOT_M[1] * n
    return {
        "closed_handle": [float(h[0]), float(h[1]), hz],
        "closed_normal": [float(n[0]), float(n[1]), 0.0],
        "hinge": [float(pivot[0]), float(pivot[1]), hz],
        "hinge_pivot": [float(pivot[0]), float(pivot[1]), hz],
        "door_mid": _door_mid(pivot, h, n, hz),
        "door_z": [hz + DOOR_Z_M[0], hz + DOOR_Z_M[1]],
        "door_open_deg": float(open_deg),
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
    }


def cloud(depth, K, T, step=2) -> np.ndarray:
    """A depth image (uint16 mm, or float m) as points (N x 3) in arm_mount: `K` the camera's 3x3 intrinsics, `T` 4x4
    arm_mount <- the image's frame; every `step`th pixel, DEPTH_RANGE_M only."""
    d = np.asarray(depth)
    d = (d.astype(float) * 1e-3 if d.dtype.kind in "ui" else d.astype(float))[::step, ::step]
    v, u = np.mgrid[0 : depth.shape[0] : step, 0 : depth.shape[1] : step]
    ok = (d > DEPTH_RANGE_M[0]) & (d < DEPTH_RANGE_M[1])
    K = np.asarray(K, float).reshape(3, 3)
    z = d[ok]
    P = np.c_[(u[ok] - K[0, 2]) / K[0, 0] * z, (v[ok] - K[1, 2]) / K[1, 1] * z, z, np.ones(len(z))]
    return (P @ np.asarray(T, float).T)[:, :3]


def vertical_planes(P, n=8, tol=WALL_TOL_M, iters=300, seed=0) -> list:
    """Vertical planes in points P (N x 3), largest first, by sequential RANSAC on their level coordinates: each
    {"n": unit normal (2), "c": centre (2), "lo", "hi": extent along the plane, "cnt": points}."""
    rng = np.random.default_rng(seed)
    xy = np.asarray(P, float)[:, :2]
    left, out = np.ones(len(xy), bool), []
    for _ in range(n):
        idx = np.flatnonzero(left)
        if len(idx) < 50:
            break
        pairs = rng.choice(idx, (iters, 2))
        t = xy[pairs[:, 1]] - xy[pairs[:, 0]]
        L = np.linalg.norm(t, axis=1)
        keep = L > 0.03
        if not keep.any():
            break
        nn = np.c_[-t[keep, 1], t[keep, 0]] / L[keep, None]
        a = xy[pairs[keep, 0]]
        counts = (np.abs(xy[idx] @ nn.T - (a * nn).sum(1)) < tol).sum(0)  # each hypothesis's inliers
        k = int(np.argmax(counts))
        inl = idx[np.abs((xy[idx] - a[k]) @ nn[k]) < tol]
        c = xy[inl].mean(0)
        _, V = np.linalg.eigh((xy[inl] - c).T @ (xy[inl] - c))
        normal = V[:, 0]
        inl = idx[np.abs((xy[idx] - c) @ normal) < tol]
        c = xy[inl].mean(0)
        along = (xy[inl] - c) @ np.array([-normal[1], normal[0]])
        out.append({"n": normal, "c": c, "lo": float(along.min()), "hi": float(along.max()), "cnt": len(inl)})
        left[inl] = False
    return out


def right_wall(door, P):
    """The microwave's right side wall in points P (arm_mount), looked for where `door` (door_from_box's) puts it:
    (its normal toward the right, the door normal it implies, its offset along that normal, its front end along the
    door normal, its points), or None."""
    h0 = np.asarray(door["closed_handle"][:2], float)
    n0 = _level(door["closed_normal"])
    e0 = np.array([-n0[1], n0[0]])  # the box door's right
    P = np.asarray(P, float)
    lo, hi = door["door_z"]
    s, t = (P[:, :2] - h0) @ e0, (P[:, :2] - h0) @ n0
    P = P[(s > -0.6) & (s < 0.4) & (t > -0.45) & (t < 0.4) & (P[:, 2] > lo + 0.02) & (P[:, 2] < hi - 0.02)]
    best = None
    for p in vertical_planes(P):
        nn = p["n"] if p["n"] @ e0 > 0 else -p["n"]
        off = float((p["c"] - h0) @ e0)
        if (
            nn @ e0 < math.cos(math.radians(WALL_TURN_DEG))
            or not WALL_FROM_HANDLE_M[0] < off < WALL_FROM_HANDLE_M[1]
            or p["hi"] - p["lo"] < WALL_MIN_DEPTH_M
            or p["cnt"] < WALL_MIN_POINTS
        ):
            continue
        if best is None or p["cnt"] > best[0]["cnt"]:
            best = (p, nn)
    if best is None:
        return None
    p, nn = best
    n1 = np.array([nn[1], -nn[0]])
    n1 = n1 if n1 @ n0 > 0 else -n1
    on = P[np.abs((P[:, :2] - p["c"]) @ nn) < WALL_TOL_M]
    return nn, n1, float(p["c"] @ nn), float(np.percentile(on[:, :2] @ n1, 97)), len(on)


def refine(door, P, source=""):
    """`door` (door_from_box's) put on the microwave's right side wall in the scene camera's points P (arm_mount):
    (the door, words). The box's door, unchanged, when the wall isn't found or doesn't agree with it (WALL_AGREE)."""
    wall = right_wall(door, P)
    if wall is None:
        return door, "no right side wall in the scene camera's depth: the box's door"
    nn, n1, off, front_end, count = wall
    h = (off + WALL_HANDLE_M[0]) * nn + (front_end - WALL_HANDLE_M[1]) * n1
    t = math.radians(WALL_DOOR_YAW_DEG)
    n = np.array([math.cos(t) * n1[0] - math.sin(t) * n1[1], math.sin(t) * n1[0] + math.cos(t) * n1[1]])
    h0, n0 = np.asarray(door["closed_handle"][:2], float), _level(door["closed_normal"])
    moved = float(np.linalg.norm(h - h0))
    turned = math.degrees(abs(math.atan2(n0[0] * n[1] - n0[1] * n[0], n0 @ n)))
    if moved > WALL_AGREE[0] or turned > WALL_AGREE[1]:
        far = f"{moved * 100:.0f} cm / {turned:.0f} deg"
        return door, f"the right side wall puts the door {far} from the box: the box's"
    e = np.array([-n[1], n[0]])
    hz = door["closed_handle"][2]
    pivot = h + DOOR_PIVOT_M[0] * e + DOOR_PIVOT_M[1] * n
    out = dict(door)
    out.update(
        closed_handle=[float(h[0]), float(h[1]), hz],
        closed_normal=[float(n[0]), float(n[1]), 0.0],
        hinge=[float(pivot[0]), float(pivot[1]), hz],
        hinge_pivot=[float(pivot[0]), float(pivot[1]), hz],
        door_mid=_door_mid(pivot, h, n, hz),
        source=source or door.get("source", ""),
    )
    return out, f"on the right side wall ({count} points; {moved * 100:.1f} cm, {turned:.1f} deg from the box)"


def moved(door: dict, by) -> dict:
    """`door` moved by `by` (level, m): its handle, hinge, pivot and face, nothing else."""
    out = dict(door)
    for k in ("closed_handle", "hinge", "hinge_pivot", "door_mid"):
        if door.get(k) is not None:
            v = [float(x) for x in door[k]]
            v[0], v[1] = v[0] + float(by[0]), v[1] + float(by[1])
            out[k] = v
    return out


def front_face(door, P):
    """`door` set as deep as the microwave's front frame in the wrist camera's points P (arm_mount) has it: (the
    door, words). The door unchanged when no plane is found (or no points)."""
    if P is None or len(P) == 0:
        return door, "no wrist camera depth: the door as it was"
    h0, n0 = np.asarray(door["closed_handle"][:2], float), _level(door["closed_normal"])
    e0 = np.array([-n0[1], n0[0]])  # hinge -> handle
    face = np.asarray(door["door_mid"][:2], float)
    lo, hi = door["door_z"]
    P = np.asarray(P, float)
    s, d = (P[:, :2] - h0) @ e0, (face - P[:, :2]) @ n0
    P = P[
        (s > WRIST_SPAN_M[0]) & (s < WRIST_SPAN_M[1]) & (d > WRIST_DEPTH_M[0]) & (d < WRIST_DEPTH_M[1])
        & (P[:, 2] > lo - 0.02) & (P[:, 2] < hi + 0.05)
    ]  # fmt: skip
    best = None
    for p in vertical_planes(P, n=6, tol=WRIST_TOL_M):
        if abs(float(p["n"] @ n0)) < math.cos(math.radians(WRIST_TURN_DEG)) or p["cnt"] < WRIST_MIN_POINTS:
            continue
        if best is None or p["cnt"] > best["cnt"]:
            best = p
    if best is None:
        return door, "no front frame in the wrist camera's depth: the door as it was"
    deeper = float((face - np.asarray(best["c"][:2], float)) @ n0) - WRIST_BEHIND_FACE_M
    out = moved(door, -deeper * n0)
    words = f"the front frame in the wrist camera's depth ({best['cnt']} points): {100 * deeper:+.1f} cm deeper"
    return out, words


def _door_mid(pivot, h, n, hz) -> list:
    """The closed door's front face midway between the pivot and the handle, DOOR_FACE_M in front of the pivot."""
    m = (np.asarray(pivot) + np.asarray(h)) / 2.0
    m = m + (DOOR_FACE_M - float((m - pivot) @ n)) * n
    return [float(m[0]), float(m[1]), float(hz + (DOOR_Z_M[0] + DOOR_Z_M[1]) / 2.0)]


def yaw_matrix(deg) -> np.ndarray:
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])


def mock_door() -> dict:
    """The mock's door: MOCK_BOX's (no orchestrator, no perception)."""
    c, yaw = MOCK_BOX
    return door_from_box(c, yaw_matrix(yaw), source="the mock's microwave (scene_door.MOCK_BOX)")


def pose_matrix(pose: dict) -> np.ndarray:
    """A world-state last_pose (x, y, z, qx, qy, qz, qw) as a 4x4."""
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([pose["qx"], pose["qy"], pose["qz"], pose["qw"]]).as_matrix()
    T[:3, 3] = [pose["x"], pose["y"], pose["z"]]
    return T


def record(world: dict, instance_id: str = "") -> tuple[str, dict]:
    """The microwave's record in a world-state snapshot (dict): the selected instance's when it is a microwave with a
    pose, else the microwave seen last. Raises NoMicrowave."""
    objects = (world or {}).get("objects") or {}
    rec = objects.get(instance_id) or {}
    if rec.get("perception_class") == CLASS and rec.get("last_pose"):
        return instance_id, rec
    seen = [(k, v) for k, v in objects.items() if v.get("perception_class") == CLASS and v.get("last_pose")]
    if not seen:
        raise NoMicrowave("no microwave with a pose in the orchestrator's world state")
    return max(seen, key=lambda kv: kv[1].get("last_seen") or 0.0)


def median_box(samples) -> tuple[np.ndarray, np.ndarray]:
    """The median of several boxes [(c, R)]: the centres' median, the front's heading's median (about up)."""
    cs = np.array([c for c, _ in samples], float)
    c = np.median(cs, axis=0)
    yaws = []
    for ci, R in samples:
        f = front(ci, R)
        yaws.append(math.atan2(f[1], f[0]))
    y0 = yaws[0]
    yaw = y0 + float(np.median([math.remainder(y - y0, 2 * math.pi) for y in yaws]))
    return c, yaw_matrix(math.degrees(yaw))


def collect(get_world, to_arm, instance_id="", now=time.time, sleep=time.sleep, log=print, checkpoint=lambda: None):
    """The microwave's box in arm_mount from the world state, fresh: up to SAMPLES poses with distinct last_seen within
    SAMPLE_WINDOW_S (`get_world()` -> snapshot dict, or None when the orchestrator doesn't answer), each moved by
    `to_arm` (4x4: arm_mount <- the scene camera's optical frame), their median. Returns (c, R, words). Raises
    NoMicrowave. `checkpoint()`: each round (the action's ctx.checkpoint: Stop heard while it samples)."""
    samples, seen, t0, why = [], set(), now(), "no answer from the orchestrator's get_world_state"
    key = instance_id
    while len(samples) < SAMPLES and now() - t0 < SAMPLE_WINDOW_S:
        checkpoint()
        world = get_world()
        if world is not None:
            try:
                key, rec = record(world, instance_id)
            except NoMicrowave as e:
                why = str(e)
            else:
                stamp = float(rec.get("last_seen") or 0.0)
                age = now() - stamp
                if age > FRESH_S:
                    why = f"the microwave ({key}) was last seen {age:.0f} s ago"
                elif stamp not in seen:
                    seen.add(stamp)
                    T = np.asarray(to_arm, float) @ pose_matrix(rec["last_pose"])
                    samples.append((T[:3, 3], T[:3, :3]))
        sleep(0.1)
    if not samples:
        raise NoMicrowave(why)
    c, R = median_box(samples)
    return c, R, f"{key}: {len(samples)} pose(s) from the world state"


def summary(door: dict) -> str:
    return json.dumps({k: door[k] for k in ("closed_handle", "closed_normal", "hinge_pivot", "door_z")})
