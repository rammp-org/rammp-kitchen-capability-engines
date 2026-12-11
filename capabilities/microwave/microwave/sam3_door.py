"""The close's door from the scene camera and SAM 3: the microwave's body, not its door.

Right before the close plans (and for its floor box), the node asks SAM 3 (rammp-perception's Detect service, on the
scene camera's colour image) for "microwave" and, in a separate call, for "microwave door". The body is the
microwave's mask less the door's (`body_mask`): with the door open, a detector's microwave (odom3d's box, the scene
segmenter's) takes the door in with the body and lands centimetres off; SAM 3's door mask takes it back out.

From the body's points (the scene camera's depth under that mask, in arm_mount; `cloud`), `measure` finds:

* its right side wall (right of someone facing the microwave; the scene camera, right of the arm, sees it nearly
  square on): a vertical plane, which gives the microwave's heading and where its right side is;
* the front of its control panel (the strip of the front just left of that wall): how far out the front is;
* the panel's top: how high the microwave stands.

Without that wall in view (the chair parked so the camera looks at the microwave head-on) there is no door: the front
alone gives the heading only to +-12 deg (12-09 to 12-11), so the close refuses and the floor box isn't shown. The
wall is picked as the outermost plane square to the front at the body's right extent (its points' RIGHT_PCT
percentile along `right`, 0.2 cm from the wall where both are seen), not the cavity's inner wall or the cabinet.

`door_from_body` puts the closed door on that: its handle WALL_HANDLE_M from the wall and out of the panel's front,
HANDLE_BELOW_TOP_M below the top, its normal turned DOOR_YAW_DEG from the body's; the rest of the door is this
microwave's own shape (DOOR_PIVOT_M, DOOR_Z_M, DOOR_FACE_M, the door files' medians), and how far it is open is the
push-open's OPEN_DEG, taken, not measured.

Measured (data/mw_sam3_door): the seven opens with the door at ~100 deg from 12-09 afternoon to 12-10, SAM 3's body
after the push-open against the door the open had just measured with the wrist camera, leave-one-out: the handle
0.6 cm along the front, 0.4 cm out, 0.4 cm in height and 1.2 deg RMS (worst 1.0 cm, 0.8 cm, 0.5 cm, 2.0 deg). On the
three 12-11 closes that seated, the hand met the shut door -0.2 to +1.9 cm from this door along its normal (the world
state's box: 2.2 to 4.2 cm). These numbers hold for the scene camera's calibration (its TF to the arm) as it was from
12-09 afternoon to 12-11: the 12-08 opens, before it changed, sit 7 cm and 6 deg off; recalibrating the scene camera
means measuring these offsets again.
"""

from __future__ import annotations

import math
import time

import numpy as np

# the closed door's handle from the body (the body's frame: `right` the wall's outward normal, `out` toward the arm):
# along `right` from the wall (negative: left of it), along `out` from the panel's front; below the panel's top
WALL_HANDLE_M = (-0.115, 0.029)
HANDLE_BELOW_TOP_M = 0.112
DOOR_YAW_DEG = 1.5  # the closed door's normal from the body's `out` (deg, CCW from above)
# this microwave's door from its handle (as scene_door had them, the door files' medians): the hinge's pivot along e
# (hinge -> handle) and n (out), the door's bottom and top from the handle's height, its face in front of the pivot
DOOR_PIVOT_M = (-0.332, -0.043)
DOOR_Z_M = (-0.077, 0.122)
DOOR_FACE_M = 0.011
OPEN_DEG = 100.0  # the push-open's opening (98-101 deg in every open on record), taken, not measured
PROMPTS = ("microwave", "microwave door")  # asked separately: one reply paints each pixel with one instance only
DOOR_DILATE_PX, BODY_ERODE_PX = 4, 2  # the door's mask grown, the body's shrunk (mixed depth at their edges)
DOOR_IS_ALL = 0.8  # a "door" covering this much of the microwave is SAM 3 calling the whole microwave a door: ignored
DEPTH_RANGE_M = (0.2, 2.5)
Z_BAND_M = 0.25  # body points within this of their median height (the counter's edge, stray depth out)
PLANE_TOL_M = 0.01
FRONT_MAX_DEG = 40.0  # the front: a plane facing the arm within this ...
FRONT_MIN_EXTENT_M = 0.15  # ... this long
WALL_MAX_DEG = 25.0  # the wall: square to the front within this ...
WALL_MIN_EXTENT_M = 0.12  # ... this long ...
WALL_MIN_FRACTION = 0.04  # ... with this share of the body's points ...
WALL_AT_EXTENT_M = 0.03  # ... and this near the body's right extent (its points' RIGHT_PCT along `right`)
RIGHT_PCT = 95
PANEL_M = (-0.14, -0.02)  # the control panel: this strip of the front, along `right` from the wall
MIN_POINTS = 2000
MAX_POINTS = 12000  # the body's points subsampled to this many (the fit's time)


class NoMicrowave(Exception):
    """SAM 3 found no microwave, or its body gave no front to measure."""


def body_mask(microwaves, doors):
    """The microwave's body: the best-scoring of `microwaves` less every one of `doors` (each a bool mask, grown by
    DOOR_DILATE_PX), shrunk by BODY_ERODE_PX. `microwaves`, `doors`: [(score, mask)]. None without a microwave."""
    from scipy import ndimage

    if not microwaves:
        return None
    mw = np.asarray(max(microwaves, key=lambda t: t[0])[1], bool)
    door = np.zeros_like(mw)
    for _, m in doors:
        m = np.asarray(m, bool)
        if m.shape == mw.shape and (m & mw).sum() <= DOOR_IS_ALL * mw.sum():
            door |= m
    body = mw & ~ndimage.binary_dilation(door, iterations=DOOR_DILATE_PX)
    return ndimage.binary_erosion(body, iterations=BODY_ERODE_PX)


def cloud(depth, K, T, mask) -> np.ndarray:
    """The points (N x 3, arm_mount) of a depth image (uint16 mm, or float mm) under `mask`: `K` 3x3, `T` 4x4
    arm_mount <- the image's frame."""
    v, u = np.nonzero(mask)
    d = np.asarray(depth)[v, u].astype(float) * 1e-3
    ok = (d > DEPTH_RANGE_M[0]) & (d < DEPTH_RANGE_M[1])
    v, u, d = v[ok], u[ok], d[ok]
    K = np.asarray(K, float).reshape(3, 3)
    P = np.c_[(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d, np.ones(len(d))]
    return (P @ np.asarray(T, float).T)[:, :3]


def vertical_planes(P, n=10, tol=PLANE_TOL_M, iters=500, seed=0) -> list:
    """Vertical planes in P (N x 3), largest first, by sequential RANSAC on the level coordinates: each {"n": unit
    normal (2), "c": centre (2), "cnt", "idx": its points' indices in P}."""
    rng = np.random.default_rng(seed)
    xy = np.asarray(P, float)[:, :2]
    left, out = np.ones(len(xy), bool), []
    for _ in range(n):
        idx = np.flatnonzero(left)
        if len(idx) < 100:
            break
        pairs = rng.choice(idx, (iters, 2))
        t = xy[pairs[:, 1]] - xy[pairs[:, 0]]
        L = np.linalg.norm(t, axis=1)
        keep = L > 0.03
        if not keep.any():
            break
        nn = np.c_[-t[keep, 1], t[keep, 0]] / L[keep, None]
        a = xy[pairs[keep, 0]]
        counts = (np.abs(xy[idx] @ nn.T - (a * nn).sum(1)) < tol).sum(0)
        k = int(np.argmax(counts))
        inl = idx[np.abs((xy[idx] - a[k]) @ nn[k]) < tol]
        normal = nn[k]
        for _ in range(2):
            c = xy[inl].mean(0)
            _, V = np.linalg.eigh((xy[inl] - c).T @ (xy[inl] - c))
            normal = V[:, 0]
            inl = idx[np.abs((xy[idx] - c) @ normal) < tol]
        out.append({"n": normal, "c": xy[inl].mean(0), "cnt": len(inl), "idx": inl})
        left[inl] = False
    return out


def _extent(Q, n) -> float:
    s = Q[:, :2] @ np.array([n[1], -n[0]])
    return float(np.percentile(s, 97) - np.percentile(s, 3))


def measure(P) -> dict:
    """The body's frame from its points P (N x 3, arm_mount): {out (2, toward the arm), right (2), wall (the right
    side's offset along `right`), front (the panel's front along `out`), top (its height), how}. Raises
    NoMicrowave."""
    P = np.asarray(P, float)
    if len(P) < MIN_POINTS:
        raise NoMicrowave(f"only {len(P)} points on the microwave's body")
    if len(P) > MAX_POINTS:
        P = P[np.random.default_rng(0).choice(len(P), MAX_POINTS, replace=False)]
    P = P[np.abs(P[:, 2] - np.median(P[:, 2])) < Z_BAND_M]
    planes = vertical_planes(P)
    to_arm = -np.median(P[:, :2], 0)
    to_arm /= np.linalg.norm(to_arm)
    fronts = []
    for p in planes:
        n = p["n"] if p["n"] @ to_arm > 0 else -p["n"]
        if n @ to_arm > math.cos(math.radians(FRONT_MAX_DEG)) and _extent(P[p["idx"]], n) >= FRONT_MIN_EXTENT_M:
            fronts.append((p["cnt"], p, n))
    if not fronts:
        raise NoMicrowave("no front facing the arm on the microwave's body")
    _, F, out = max(fronts, key=lambda t: t[0])
    right = np.array([-out[1], out[0]])
    extent = float(np.percentile(P[:, :2] @ right, RIGHT_PCT))
    walls = []
    for p in planes:
        n = p["n"] if p["n"] @ right > 0 else -p["n"]
        Q = P[p["idx"]]
        if (
            n @ right > math.cos(math.radians(WALL_MAX_DEG))
            and _extent(Q, n) >= WALL_MIN_EXTENT_M
            and p["cnt"] >= WALL_MIN_FRACTION * len(P)
            and abs(float(p["c"] @ right) - extent) < WALL_AT_EXTENT_M
        ):
            walls.append((float(p["c"] @ n), p, n))
    if not walls:
        raise NoMicrowave("the microwave's right side wall isn't in the scene camera's view")
    wall, W, wn = max(walls, key=lambda t: t[0])  # the outermost: not the cavity's inner wall
    right = wn
    out = np.array([wn[1], -wn[0]])
    out = out if out @ to_arm > 0 else -out
    how = f"its right side wall ({W['cnt']} points)"
    r = P[:, :2] @ right - wall
    panel = P[(r > PANEL_M[0]) & (r < PANEL_M[1])]
    if len(panel) < 100:
        raise NoMicrowave("no control panel beside the microwave's right side")
    s = panel[:, :2] @ out
    front = float(np.percentile(s, 97))
    near = panel[s > front - 0.02]
    top = float(np.percentile(near[:, 2], 98))
    return {"out": out, "right": right, "wall": float(wall), "front": front, "top": top, "how": how, "walled": True}


def door_from_body(m: dict, open_deg=OPEN_DEG, source="") -> dict:
    """The close's door (door_frame's fields, arm_mount) from `measure`'s body frame."""
    out, right = np.asarray(m["out"], float), np.asarray(m["right"], float)
    h = (m["wall"] + WALL_HANDLE_M[0]) * right + (m["front"] + WALL_HANDLE_M[1]) * out
    t = math.radians(DOOR_YAW_DEG)
    n = np.array([math.cos(t) * out[0] - math.sin(t) * out[1], math.sin(t) * out[0] + math.cos(t) * out[1]])
    e = np.array([-n[1], n[0]])  # along the closed door, hinge -> handle (up x n)
    hz = float(m["top"] - HANDLE_BELOW_TOP_M)
    pivot = h + DOOR_PIVOT_M[0] * e + DOOR_PIVOT_M[1] * n
    mid = (pivot + h) / 2.0  # the closed door's face midway along it, DOOR_FACE_M in front of the pivot
    mid = mid + (DOOR_FACE_M - float((mid - pivot) @ n)) * n
    return {
        "closed_handle": [float(h[0]), float(h[1]), hz],
        "closed_normal": [float(n[0]), float(n[1]), 0.0],
        "hinge": [float(pivot[0]), float(pivot[1]), hz],
        "hinge_pivot": [float(pivot[0]), float(pivot[1]), hz],
        "door_mid": [float(mid[0]), float(mid[1]), hz + (DOOR_Z_M[0] + DOOR_Z_M[1]) / 2.0],
        "door_z": [hz + DOOR_Z_M[0], hz + DOOR_Z_M[1]],
        "door_open_deg": float(open_deg),
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
    }


# the mock's microwave (no camera): a body that puts the closed handle 0.70 m out and 0.23 m right of the arm
MOCK_BODY = {"out": (-1.0, 0.0), "right": (0.0, -1.0), "wall": 0.345, "front": -0.729, "top": 0.447}


def mock_door() -> dict:
    return door_from_body(MOCK_BODY, source="the mock's microwave (sam3_door.MOCK_BODY)")


def summary(door: dict) -> str:
    r = lambda v: [round(float(x), 3) for x in v]  # noqa: E731
    return (
        f"handle {r(door['closed_handle'])}, normal {r(door['closed_normal'][:2])}, hinge {r(door['hinge_pivot'][:2])}"
    )
