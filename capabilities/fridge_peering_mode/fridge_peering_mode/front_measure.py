"""The fridge front measured once as a run starts, by two independent methods; the run is refused
when they disagree. Nothing moves toward the fridge on odom3d's front alone (docs/shelf_view.md,
"The fridge front").

Why: odom3d's box front is 85-417 mm toward the robot (the open door counts as fridge) and its
centre 74-195 mm toward the hinge (the 2026-12-08 front study on three chair bags,
rammp-demo-evidence 2026-12-08-fridge-front-estimator, errors of the held front quoted below).

  SAM 3   one Detect on the scene camera with front_prompts (fridge, door, interior), lifted with
          the registered depth frame of the same stamp. Door open (an interior is seen): the
          fridge's pixels less the door's (grown DOOR_DILATE_PX), those within NEAR_BAND_M of
          their 30th percentile range; the front is the FRONT_PCT percentile of their offsets along
          the robot's forward axis (+2..+8 mm). Door closed (no interior): the door's face (the
          strongest 1 cm peak of its eroded pixels' offsets) + front_door_face_ahead_m
          (+4..+8 mm).
  depth   per depth frame, inside SAM 3's fridge less its door, grown by FRAME_REACH_M to take in
          the cabinet's face frame (and less the door's pixels grown the same): the nearest level
          plane facing the robot that is at least PLANE_MIN_WIDTH_M wide and
          PLANE_MIN_HEIGHT_M tall with PLANE_MIN_FRAC of the strongest plane's points (the
          cabinet's face frame, or the closed door), its yaw within front_check_yaw_deg of
          forward, + front_check_plane_ahead_m; the median over front_check_frames frames
          (-8..+15 mm; alone it sometimes locks onto the back wall: a cross-check only).

The front: SAM 3's, if the depth plane is within front_max_disagreement_m of it; else, or if
either fails, none (the run is refused). Its normal is the robot's forward axis, level: no yaw is
fitted (a free yaw fits the door or a wall; forward was within 0.8-3.3 deg of the truth). Its
lateral centre comes from the interior's pixels (door open), else the door's (closed), else
odom3d's box; its height centre from SAM 3's points within FACE_BAND_M of the front; its width
and height are the fridge's known dims (fridge_width_m, fridge_height_m), not measured.

SAM 3's label image gives each pixel to one mask, the higher score winning where masks overlap: a
lower-scored mask loses its overlap (a duplicate, or the door under the fridge's mask, can be left
with no pixels at all). So a region is the union of every mask of its role, and a mask left with
under LOST_FRAC of its box also takes the fridge's pixels inside its box (the door to take out,
the interior for the lateral centre).

Pure (numpy, cv2) above FrontMeasure, which is the ROS side.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import geometry as geo
from . import items as itm

FRIDGE, DOOR, INTERIOR = "fridge", "door", "interior"
ROLES = (FRIDGE, DOOR, INTERIOR)
MIN_SCORE = {FRIDGE: 0.4, DOOR: 0.5, INTERIOR: 0.5}  # as the study
INTERIOR_IN_DOOR = 0.7  # an "interior" whose box is this much inside the door's is the door
LOST_FRAC = 0.3  # a mask owning less than this of its box lost its pixels to a higher score
DOOR_DILATE_PX = 2  # the door's pixels grown by this (5 x 5) before they are removed
DOOR_ERODE_PX = 4  # the closed door's pixels shrunk by this (9 x 9): its face only
NEAR_PCT, NEAR_BAND_M = 30.0, 0.6  # SAM 3 points kept within this of this percentile's range
FRONT_PCT = 5.0  # the front: this percentile of the points' offsets along forward
EXTENT_PCT = (8.0, 92.0)  # a centre: the middle of these percentiles
FACE_BAND_M = 0.05  # the height centre: from the points this close behind the front (not the top)
MIN_POINTS = 200  # depth points a SAM 3 estimate needs
MIN_CENTRE_POINTS = 300  # ... a lateral centre from the interior or the door
Z_RANGE = (0.15, 4.0)  # usable depth, m
FRAME_REACH_M = 0.12  # the depth plane's ROI: SAM 3's fridge grown by this (the face frame)
PLANE_STRIDE = 2  # px
# a face-frame plane: tall, but maybe only one stile wide (chair, 12-08: the hinge side's stile is
# behind the open door and the door is out of the ROI; the far stile alone is 7 cm wide)
PLANE_MIN_WIDTH_M, PLANE_MIN_HEIGHT_M, PLANE_MIN_FRAC = 0.05, 0.25, 0.3
PLANE_BAND_M = 0.015
YAW_EDGE_DEG = 0.5  # a plane whose yaw is this close to the window's edge is turned past it
LEVEL_MAX_NZ = 0.3  # a point's normal is level if its up component is under this
MIN_CHECK_FRAC = 0.5  # of the depth frames, at least this many must give a plane
SAM3_WAIT_S, SAM3_TIMEOUT_S = 2.0, 10.0  # for the service; for one Detect (as arm_views)
SYNC_S = 0.1  # a depth frame within this of SAM 3's frame's stamp is its depth (the chair is still)
FRAMES_WAIT_S = 3.0  # for the scene camera's depth frames


# ------------------------------------------------------------------ axes and points


def robot_axes(forward_S, up_S):
    """(n, a, up) in S: n the robot's forward made level (INTO the fridge), a to its left, up."""
    up = np.asarray(up_S, dtype=float)
    up = up / np.linalg.norm(up)
    n = np.asarray(forward_S, dtype=float)
    n = n - float(n @ up) * up
    n = n / np.linalg.norm(n)
    return n, np.cross(up, n), up


def lift_camera(depth_m, K, stride=1):
    """(rows, cols, 3) points in the camera's optical frame of a depth image (m) every `stride`
    px, NaN where there is no depth."""
    d = np.asarray(depth_m, dtype=float)[::stride, ::stride].copy()
    d[~np.isfinite(d) | (d < Z_RANGE[0]) | (d > Z_RANGE[1])] = np.nan
    v, u = np.mgrid[0 : d.shape[0], 0 : d.shape[1]]
    u, v = u * stride, v * stride
    K = np.asarray(K, dtype=float)
    return np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], -1)


def to_S(P_cam, T_S_cam, point=True):
    T = np.asarray(T_S_cam, dtype=float)
    return P_cam @ T[:3, :3].T + (T[:3, 3] if point else 0.0)


def lift(depth_m, K, T_S_cam, stride=1):
    """(rows, cols, 3) points in S of a depth image (m) every `stride` px, NaN where no depth."""
    return to_S(lift_camera(depth_m, K, stride), T_S_cam)


def grid_normals(P, k=2, max_jump=0.04):
    """Unit normals of an organised grid of camera-frame points from central differences k cells
    apart; NaN at the border and across depth jumps over max_jump (m)."""
    dx = P[k:-k, 2 * k :] - P[k:-k, : -2 * k]
    dy = P[2 * k :, k:-k] - P[: -2 * k, k:-k]
    N = np.cross(dx, dy)
    with np.errstate(invalid="ignore", divide="ignore"):
        N = N / np.linalg.norm(N, axis=-1, keepdims=True)
        bad = (np.abs(dx[..., 2]) > max_jump) | (np.abs(dy[..., 2]) > max_jump)
    N[bad] = np.nan
    out = np.full_like(P, np.nan)
    out[k:-k, k:-k] = N
    return out


def _grow(mask, r):
    if r <= 0 or not mask.any():
        return mask
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def _shrink(mask, r):
    if r <= 0:
        return mask
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return cv2.erode(mask.astype(np.uint8), k).astype(bool)


def box_mask(box, shape, pad=0.0):
    """Pixels inside box (x0, y0, x1, y1), grown by `pad` of its size on each side."""
    x0, y0, x1, y1 = (float(v) for v in box)
    w, h = x1 - x0, y1 - y0
    x0, x1, y0, y1 = x0 - pad * w, x1 + pad * w, y0 - pad * h, y1 + pad * h
    v, u = np.mgrid[0 : shape[0], 0 : shape[1]]
    return (u >= x0) & (u < x1) & (v >= y0) & (v < y1)


def _inside(a, b):
    """How much of box a lies inside box b (0..1)."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    return w * h / area


def _mid(x):
    lo, hi = np.percentile(x, EXTENT_PCT)
    return float((lo + hi) / 2.0)


# ------------------------------------------------------------------ SAM 3's estimate


@dataclass
class Regions:
    fridge: np.ndarray  # every fridge (and interior) mask's pixels
    door: np.ndarray  # the door's pixels (its box too where it lost them), to take out
    interior: np.ndarray  # the interior's pixels (recovered from its box where it lost them)
    closed: bool
    counts: dict = field(default_factory=dict)


def _owned(labels, det, fallback):
    """A detection's pixels in the label image; where it lost most of them (under fewer than
    LOST_FRAC of its box) to a higher-scored mask, also `fallback`'s pixels inside its box."""
    own = labels == det[0] if det[0] else np.zeros(labels.shape, bool)
    box = [float(v) for v in det[3]]
    area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    if own.sum() < LOST_FRAC * area:
        own = own | (fallback & box_mask(box, labels.shape))
    return own


def regions(labels, dets) -> tuple:
    """(Regions, '') from SAM 3's label image and `dets` [(mask_id, role, score, box)], or
    (None, why)."""
    labels = np.asarray(labels)
    keep = [d for d in dets if d[1] in ROLES and float(d[2]) >= MIN_SCORE[d[1]]]
    fridges = [d for d in keep if d[1] == FRIDGE]
    doors = sorted((d for d in keep if d[1] == DOOR), key=lambda d: -float(d[2]))
    door_box = [float(v) for v in doors[0][3]] if doors else None

    def not_door(d):
        return door_box is None or _inside([float(v) for v in d[3]], door_box) < INTERIOR_IN_DOOR

    interiors = [d for d in keep if d[1] == INTERIOR and not_door(d)]
    counts = {"fridge": len(fridges), "door": len(doors), "interior": len(interiors)}
    if not fridges and not interiors:
        return None, "SAM 3 found no fridge on the scene camera"
    if not doors and not interiors:
        return None, "SAM 3 found neither the fridge's door nor its inside"
    fridge = np.isin(labels, [d[0] for d in fridges if d[0]])
    door = np.zeros(labels.shape, bool)
    for d in doors:  # each door instance (a duplicate's pixels are the door too)
        door |= _owned(labels, d, fridge)
    interior = np.zeros(labels.shape, bool)
    for d in interiors:
        interior |= _owned(labels, d, fridge & ~door)
    return Regions(
        fridge=fridge | interior,
        door=door,
        interior=interior,
        closed=not interiors,
        counts=counts,
    ), ""


@dataclass(frozen=True)
class SamFront:
    offset: float  # the body front along n (n . p in S), m
    lateral: float | None  # its centre along a, m (None: not measured)
    height: float  # its centre along up, m
    closed: bool  # the door is shut
    lateral_from: str  # "interior", "door" or ""
    points: int
    roi: np.ndarray = field(repr=False)  # the fridge's pixels less the door's: where its face is
    door: np.ndarray = field(repr=False)  # the door's pixels (grown): never its face


def sam_front(labels, dets, depth_m, K, T_S_cam, axes, face_ahead) -> tuple:
    """(SamFront, '') or (None, why): SAM 3's front from one detection on a camera and the depth
    frame of its stamp (registered to its image: same size, its intrinsics K), the camera at
    T_S_cam; axes from robot_axes; face_ahead: how far the closed door's face is in front of
    the body's front (m)."""
    depth_m = np.asarray(depth_m, dtype=float)
    labels = itm.resample_mask(np.asarray(labels), depth_m.shape)
    reg, why = regions(labels, dets)
    if reg is None:
        return None, why
    n, a, up = axes
    P = lift(depth_m, K, T_S_cam)
    valid = np.isfinite(P).all(-1)
    if reg.closed:
        face = _shrink(reg.door, DOOR_ERODE_PX) & valid
        pts = P[face]
        if len(pts) < MIN_POINTS:
            return None, f"only {len(pts)} depth points on the closed door's face"
        s = pts @ n
        bins = np.arange(s.min() - 0.02, s.max() + 0.03, 0.01)
        h, e = np.histogram(s, bins)
        h = np.convolve(h, [1, 1, 1], "same")
        peak = (e[np.argmax(h)] + e[np.argmax(h) + 1]) / 2.0
        on = np.abs(s - peak) < PLANE_BAND_M
        return SamFront(
            offset=float(np.median(s[on])) + float(face_ahead),
            lateral=_mid(pts[on] @ a) if on.sum() >= MIN_CENTRE_POINTS else None,
            height=_mid(pts[on] @ up),
            closed=True,
            lateral_from="door" if on.sum() >= MIN_CENTRE_POINTS else "",
            points=int(on.sum()),
            roi=reg.fridge | reg.door,  # the closed door is the fridge's face
            door=np.zeros(reg.door.shape, bool),
        ), ""
    gone = _grow(reg.door, DOOR_DILATE_PX)
    roi = reg.fridge & ~gone
    region = roi & valid
    pts, z = P[region], depth_m[region]
    if len(pts) < MIN_POINTS:
        return None, f"only {len(pts)} depth points on the fridge once its door is taken out"
    near = np.abs(z - np.percentile(z, NEAR_PCT)) < NEAR_BAND_M
    pts = pts[near]
    if len(pts) < MIN_POINTS:
        return None, f"only {len(pts)} depth points near the fridge's front"
    inner = P[reg.interior & ~gone & valid]
    lat = _mid(inner @ a) if len(inner) >= MIN_CENTRE_POINTS else None
    s = pts @ n
    offset = float(np.percentile(s, FRONT_PCT))
    face = pts[s <= offset + FACE_BAND_M]  # the body's front face: not its top seen from above
    return SamFront(
        offset=offset,
        lateral=lat,
        height=_mid((face if len(face) >= MIN_CENTRE_POINTS else pts) @ up),
        closed=False,
        lateral_from="interior" if lat is not None else "",
        points=int(len(pts)),
        roi=roi,
        door=gone,
    ), ""


# ------------------------------------------------------------------ the depth plane


def face_plane(P, N, cam_S, n, yaw_deg, up):
    """The nearest qualifying level plane facing the camera (module docstring), or None: (m, d)
    with m its level unit normal (within yaw_deg of n, INTO the scene) and m . p = d on it. P, N:
    (k, 3) points and normals in S."""
    ok = np.isfinite(P).all(1) & np.isfinite(N).all(1)
    ok[ok] &= np.abs(N[ok] @ up) < LEVEL_MAX_NZ
    P = P[ok]
    if len(P) < MIN_POINTS:
        return None
    a = np.cross(up, n)
    Q = np.stack([P @ n, P @ a], 1)  # level coordinates
    cam = np.array([float(cam_S @ n), float(cam_S @ a)])
    if float((np.median(Q, 0) - cam) @ [1.0, 0.0]) < 0:
        return None  # the fridge is behind the camera along forward

    def sharpness(yaws):
        U = np.stack([np.cos(yaws), np.sin(yaws)], 1)
        S = Q @ U.T
        idx = ((S - S.min(0)) / 0.01).astype(np.int64)
        return np.array([float((np.bincount(idx[:, j]) ** 2.0).sum()) for j in range(len(yaws))])

    w = np.radians(float(yaw_deg))
    ys = np.arange(-w, w + 1e-9, np.radians(0.5)) if w > 0 else np.zeros(1)
    yb = ys[int(np.argmax(sharpness(ys)))]
    fine = yb + np.radians(np.arange(-0.6, 0.61, 0.1))
    yb = float(np.clip(fine[int(np.argmax(sharpness(fine)))], -w, w))
    m2 = np.array([np.cos(yb), np.sin(yb)])
    s = Q @ m2
    bins = np.arange(s.min() - 0.02, s.max() + 0.03, 0.01)
    h, e = np.histogram(s, bins)
    h = np.convolve(h, [1, 1, 1], "same")
    c = (e[:-1] + e[1:]) / 2.0
    peaks = [i for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] >= h[i + 1] and h[i]]
    if not peaks:
        return None
    best = max(h[i] for i in peaks)
    lat = Q @ np.array([-m2[1], m2[0]])
    for i in sorted(peaks, key=lambda i: c[i]):  # nearest the robot first
        on = np.abs(s - c[i]) < PLANE_BAND_M
        if on.sum() < 30 or h[i] < PLANE_MIN_FRAC * best:
            continue
        tall = np.ptp(np.percentile(P[on] @ up, [3, 97]))
        wide = np.ptp(np.percentile(lat[on], [3, 97]))
        if tall >= PLANE_MIN_HEIGHT_M and wide >= PLANE_MIN_WIDTH_M:
            m = m2[0] * n + m2[1] * a
            return m, float(np.median(P[on] @ m))
    return None


def plane_offset(plane, axes, lateral, height):
    """Where a plane (m, d) crosses the line along n through (lateral, height): its offset along
    n (m)."""
    m, d = plane
    n, a, up = axes
    c = a * lateral + up * height
    return float((d - m @ c) / (m @ n))


def plane_roi(sam: SamFront, depth_m, K, reach_m=FRAME_REACH_M):
    """Where the depth cross-check looks: SAM 3's fridge less its door, grown by reach_m (at the
    fridge's median depth) to take in the cabinet's face frame round it, less the door's pixels
    grown the same: never the door, nothing far from the fridge."""
    z = np.asarray(depth_m, dtype=float)[sam.roi]
    z = z[np.isfinite(z) & (z > 0)]
    r = int(round(float(K[0][0]) * reach_m / float(np.median(z)))) if len(z) else 0
    return _grow(sam.roi, r) & ~_grow(sam.door, r)


def depth_plane(depth_m, K, T_S_cam, roi, axes, yaw_deg):
    """(plane, '') of one depth frame inside the pixel mask `roi` (plane_roi), or (None, why)."""
    n, a, up = axes
    Pc = lift_camera(depth_m, K, PLANE_STRIDE)
    P, N = to_S(Pc, T_S_cam), to_S(grid_normals(Pc), T_S_cam, point=False)
    rows, cols = P.shape[:2]
    roi = np.asarray(roi, bool)[::PLANE_STRIDE, ::PLANE_STRIDE][:rows, :cols]
    plane = face_plane(P[roi], N[roi], np.asarray(T_S_cam, dtype=float)[:3, 3], n, yaw_deg, up)
    if plane is None:
        return None, "no plane facing the robot"
    why = turned(plane, axes, yaw_deg)
    return (None, why) if why else (plane, "")


def turned(plane, axes, yaw_deg) -> str:
    """'' if the plane's yaw from forward is inside the window, else why not. The search keeps to
    the window, so a plane turned further (the open door, 15 deg on the chair) comes out pinned at
    its edge: that is refused too."""
    n, a, _ = axes
    yaw = float(np.degrees(np.arctan2(plane[0] @ a, plane[0] @ n)))
    edge = yaw_deg > YAW_EDGE_DEG and abs(yaw) > yaw_deg - YAW_EDGE_DEG
    if abs(yaw) > float(yaw_deg) + 1e-6 or edge:
        return f"the plane is turned {yaw:+.1f} deg from forward (window {yaw_deg:g} deg)"
    return ""


# ------------------------------------------------------------------ the two together


def front_dict(offset, lateral, height, axes, width, tall, depth) -> dict:
    """A front (as fridge_front's: origin, R, normal, width, height, depth) in S."""
    n, a, up = axes
    return dict(
        origin=n * offset + a * lateral + up * height,
        R=geo.detector_rotation(n, up),
        normal=n.copy(),
        width=float(width),
        height=float(tall),
        depth=float(depth),
    )


def cross_check(sam_offset, check_offsets, frames, max_gap):
    """(median of the depth checks, '') if enough frames gave one and it is within max_gap (m) of
    SAM 3's, else (median or None, why)."""
    got = [float(v) for v in check_offsets if v is not None]
    need = max(1, int(np.ceil(MIN_CHECK_FRAC * frames)))
    if len(got) < need:
        return None, (
            f"the depth cross-check found the fridge's face in only {len(got)} of {frames} frames"
        )
    med = float(np.median(got))
    gap = abs(med - float(sam_offset))
    if gap > max_gap:
        return med, (
            f"SAM 3 and the depth cross-check put the fridge's front {gap * 1000:.0f} mm apart "
            f"(more than {max_gap * 1000:.0f} mm)"
        )
    return med, ""


# ------------------------------------------------------------------ ROS


def _ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _matrix(tf) -> np.ndarray:
    t, r = tf.transform.translation, tf.transform.rotation
    return geo.transform_from_pq((t.x, t.y, t.z), (r.x, r.y, r.z, r.w))


class MeasureError(Exception):
    """The front couldn't be measured or the two methods disagree: nothing may move. `report`:
    what was measured (for the log)."""

    def __init__(self, why, report=None):
        super().__init__(why)
        self.report = dict(report or {})


@dataclass
class Odom3dPrior:
    """odom3d's fridge: its front (fridge_front's dict, S), its 2D box on the scene image."""

    front: dict | None
    box: tuple | None
    instance_id: str = ""


class FrontMeasure:
    """Measures the front on the scene camera (make it inside execute(): its subscriptions are
    the action's). measure() blocks for about one SAM 3 Detect."""

    def __init__(self, engine, cfg, sam3_client, tf, log, cancelled=lambda: False):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image

        self._sam3, self._tf, self._log, self._cancelled = sam3_client, tf, log, cancelled
        self.color_topic = cfg["scene_color_topic"]
        self.depth_topic = cfg["scene_depth_topic"]
        self.info_topic = cfg["scene_camera_info_topic"]
        self.prompts = {
            FRIDGE: str(cfg["front_fridge_prompt"]),
            DOOR: str(cfg["front_door_prompt"]),
            INTERIOR: str(cfg["front_interior_prompt"]),
        }
        self.face_ahead = float(cfg["front_door_face_ahead_m"])
        self.plane_ahead = float(cfg["front_check_plane_ahead_m"])
        self.frames = int(cfg["front_check_frames"])
        self.max_gap = float(cfg["front_max_disagreement_m"])
        self.yaw_deg = float(cfg["front_check_yaw_deg"])
        self.width, self.tall = float(cfg["fridge_width_m"]), float(cfg["fridge_height_m"])
        self.depth = float(cfg["obstacle_body_depth_m"])
        self._lock = threading.Condition()
        self._depths = deque(maxlen=90)  # (msg, received monotonic): ~3 s at 30 Hz
        self._info = None
        sub, qos = engine.create_action_subscription, qos_profile_sensor_data
        sub(Image, self.depth_topic, self._on_depth, qos)
        sub(CameraInfo, self.info_topic, self._on_info, qos)

    def _on_depth(self, msg) -> None:  # on the executor: never blocks
        with self._lock:
            self._depths.append((msg, time.monotonic()))
            self._lock.notify_all()

    def _on_info(self, msg) -> None:
        with self._lock:
            self._info = msg

    def _pose(self, frame_id, stamp):
        import rammp_arm
        from rclpy.time import Time
        from tf2_ros import TransformException

        S = rammp_arm.FRAME
        try:
            return _matrix(self._tf.lookup_transform(S, frame_id, Time.from_msg(stamp)))
        except TransformException:  # the chair is still: the latest
            try:
                return _matrix(self._tf.lookup_transform(S, frame_id, Time()))
            except TransformException as exc:
                raise MeasureError(f"no TF {S} -> {frame_id} ({exc})") from exc

    def _wait_frames(self, t0, timeout):
        """The first `frames` depth frames received after t0, and camera_info."""
        deadline = time.monotonic() + timeout
        with self._lock:
            while True:
                fresh = [m for m, at in self._depths if at > t0]
                if len(fresh) >= self.frames and self._info is not None:
                    return fresh[: self.frames], self._info
                if self._cancelled():
                    raise MeasureError("cancelled")
                if time.monotonic() > deadline:
                    raise MeasureError(
                        f"{len(fresh)} of {self.frames} scene depth frames and "
                        f"{'a' if self._info is not None else 'no'} camera_info within "
                        f"{timeout:g} s on {self.depth_topic}, {self.info_topic}"
                    )
                self._lock.wait(0.05)

    def _K(self, info, img):
        K = np.asarray(info.k, dtype=float).reshape(3, 3).copy()
        K[0, :] *= img.width / float(info.width or img.width)
        K[1, :] *= img.height / float(info.height or img.height)
        return K

    def _detect(self):
        if not self._sam3.wait_for_service(timeout_sec=SAM3_WAIT_S):
            raise MeasureError(f"no SAM 3 service {self._sam3.srv_name} (is the sam3 node up?)")
        req = self._sam3.srv_type.Request(
            prompts=list(self.prompts.values()),
            image_topic=self.color_topic,
            score_threshold=min(MIN_SCORE.values()),
        )
        done = threading.Event()
        fut = self._sam3.call_async(req)
        fut.add_done_callback(lambda _: done.set())
        return fut, done, time.monotonic() + SAM3_TIMEOUT_S

    def _depth_at(self, stamp_ns):
        with self._lock:
            msgs = [m for m, _ in self._depths]
        if not msgs:
            return None
        m = min(msgs, key=lambda m: abs(_ns(m.header.stamp) - stamp_ns))
        return m if abs(_ns(m.header.stamp) - stamp_ns) * 1e-9 <= SYNC_S else None

    def measure(self, axes, prior: Odom3dPrior) -> tuple:
        """(front, report) or raises MeasureError. axes: robot_axes in S."""
        t0 = time.monotonic()
        fut, done, deadline = self._detect()
        frames, info = self._wait_frames(t0, FRAMES_WAIT_S)  # while SAM 3 works
        while not done.wait(0.1):
            if self._cancelled():
                raise MeasureError("cancelled")
            if time.monotonic() > deadline:
                raise MeasureError("SAM 3 did not answer on the scene camera in time")
        t_sam = time.monotonic() - t0
        resp = fut.result()
        if not resp.success:
            raise MeasureError(f"SAM 3 on the scene camera: {resp.message}")
        dets = resp.detections
        depth_msg = self._depth_at(_ns(dets.header.stamp))
        if depth_msg is None:
            raise MeasureError("no scene depth frame at the stamp SAM 3 detected on")
        role = {p: r for r, p in self.prompts.items()}
        objs = [
            (o.mask_id, role.get(o.perception_class, ""), float(o.score), tuple(o.box))
            for o in dets.objects
        ]
        li = dets.label_image
        if not (li.width and li.height):
            labels = np.zeros((depth_msg.height, depth_msg.width), np.uint16)
        else:
            labels = itm.image_array(li)
        depth, K = itm.depth_metres(depth_msg), self._K(info, depth_msg)
        T = self._pose(depth_msg.header.frame_id, depth_msg.header.stamp)
        sam, why = sam_front(labels, objs, depth, K, T, axes, self.face_ahead)
        if sam is None:
            raise MeasureError(why)
        lateral, lat_from = sam.lateral, sam.lateral_from
        if lateral is None:
            if prior.front is None:
                raise MeasureError("no lateral centre: no inside or door seen, and no odom3d box")
            lateral, lat_from = float(np.asarray(prior.front["origin"]) @ axes[1]), "odom3d"
        roi = plane_roi(sam, depth, K)
        fits = [self._plane(m, info, roi, axes) for m in frames]
        checks = [
            None if p is None else plane_offset(p, axes, lateral, sam.height) + self.plane_ahead
            for p in fits
        ]
        yaws = [float(np.degrees(np.arctan2(p[0] @ axes[1], p[0] @ axes[0]))) for p in fits if p]
        med, why = cross_check(sam.offset, checks, len(frames), self.max_gap)
        report = {
            "sam3_m": round(sam.offset, 4),
            "depth_check_m": None if med is None else round(med, 4),
            "gap_mm": None if med is None else round(abs(med - sam.offset) * 1000.0, 1),
            "check_frames": f"{sum(c is not None for c in checks)}/{len(frames)}",
            "check_yaw_deg": round(float(np.median(yaws)), 1) if yaws else None,
            "door": "closed" if sam.closed else "open",
            "lateral_m": round(lateral, 4),
            "lateral_from": lat_from,
            "sam3_points": sam.points,
            "sam3_found": {r: sum(1 for o in objs if o[1] == r) for r in ROLES},
            "sam3_s": round(t_sam, 2),
            "total_s": round(time.monotonic() - t0, 2),
        }
        if why:
            raise MeasureError(why, report)
        front = front_dict(sam.offset, lateral, sam.height, axes, self.width, self.tall, self.depth)
        return front, report

    def _plane(self, msg, info, roi, axes):
        try:
            T = self._pose(msg.header.frame_id, msg.header.stamp)
        except MeasureError:
            return None
        depth = itm.depth_metres(msg)
        if depth.shape != roi.shape:
            return None
        plane, _ = depth_plane(depth, self._K(info, msg), T, roi, axes, self.yaw_deg)
        return plane
