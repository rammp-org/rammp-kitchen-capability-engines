"""The brim's grasp point from GPD (Grasp Pose Detection, atenpas/gpd) on the wrist camera's depth, kept in the
gripper's plane.

The wrist camera's depth (FRAMES new frames from the view, merged) is cropped to the container: within CROP_R_M of
its coarse position, above the table (the median height of the ring of points just outside the crop). GPD samples
grasps of a Robotiq 2F-85 on that cloud (detect_grasps, built into the image with gpd.patch: it prints each
grasp and takes its sample points from a file), round the cloud's points near the gripper's plane only
(SAMPLE_BAND_M: sampled from the whole cloud, few landed there and a run found no coplanar grasp 3 times in 4),
its approach kept within DIRECTION_TOL_RAD of the gripper's heading. Of those, the coplanar ones
are kept: in the gripper's plane (the vertical plane through the tool at the view, along the approach's heading)
to PLANE_TOL_M, approach and closing in it to APPROACH_TOL_DEG and CLOSING_TOL_DEG. The nearest along the heading
wins (the brim's near edge, not the far side or an insert), then the most level. Its brim edge -- the nearest of
the cloud's points between its fingers, in the plane -- is the grasp point, the same quantity the ring detector
gives (grasp.detect_ring): grasp.grasp_targets turns it into the pose with the calibrated offsets, tilt and roll.

GPD's classifier was trained on top-down grasps of household objects and scores these side pinches of a thin brim
low or negative (gen_1_5 2026-12-06: -400 to -700 for the grasps that fit), so its score only breaks ties: the
geometry (fits between the fingers, collision-free, coplanar, nearest) picks the grasp.
"""

import os
import re
import subprocess
import tempfile
import time

import numpy as np
from scipy.ndimage import label

GPD_DIR = os.environ.get("GPD_DIR", "/opt/gpd")  # the Dockerfile builds it here
BIN = os.path.join(GPD_DIR, "build", "detect_grasps")

# The hand: a Robotiq 2F-85 (85 mm stroke). GPD's hand model is two box fingers on a palm.
FINGER_WIDTH_M = 0.012  # a finger's thickness, along the closing direction
HAND_OUTER_M = 0.085 + 2 * FINGER_WIDTH_M  # outer width, fully open
HAND_DEPTH_M = 0.04  # the fingers' reach past the palm
HAND_HEIGHT_M = 0.022  # a pad's width, across the closing direction
MAX_APERTURE_M = 0.085

FRAMES = 3  # new wrist frames: merged into one cloud for GPD; the brim's edge found in each must agree to AGREE_M
FRAME_WAIT_S = 0.5  # the frame wait's slices, a checkpoint between each
AGREE_M = 0.005  # the frames' edges agree to this, as the ring detector's do (grasp.AGREE_M): this camera's
#   depth on the brim wanders 1-4 cm between frames (grasp.py's docstring)
STRIDE = 2  # every STRIDE-th pixel in each direction
DEPTH_MIN, DEPTH_MAX = 0.15, 1.2
CROP_R_M = 0.15  # around the coarse container point: the brim's radius (8.4 cm) and the coarse point's error
TABLE_RING_M = 0.05  # the table's height: the median of the points this far outside the crop
ABOVE_TABLE_M = 0.005
MAX_HEIGHT_M = 0.25  # above the table
MIN_POINTS = 300
VOXEL_M = 0.01  # the container is the largest connected group of points at this spacing: not the gripper's own
#   fingers in the wrist camera's view (as obstacles in front of the brim they block every grasp of its near edge)

SAMPLES = 2500  # at most this many of the plane's points get candidate hands round them (GPD subsamples past it)
THREADS = 4  # node param gpd_threads
TIMEOUT_S = 20.0
POLL_S = 0.1  # while GPD runs, the action's checkpoint is polled this often (a cancel kills it)
DIRECTION_TOL_RAD = 0.35  # GPD keeps only hands approaching within this of the gripper's heading
GRASP_MARGIN_M = 0.08  # the grasps' workspace past the cloud (a hand's position is its palm, behind the fingertips:
#   with 2 cm, GPD dropped every grasp of the brim's near edge)

PLANE_TOL_M = 0.015
SAMPLE_BAND_M = 0.02  # GPD looks for grasps round the cloud's points this close to the gripper's plane
APPROACH_TOL_DEG = 10.0
CLOSING_TOL_DEG = 12.0

# one line of the patched detect_grasps per grasp: its score, width, position, approach and binormal (closing)
GRASP = re.compile(
    r"^GRASP \d+ score (\S+) width (\S+) pos (\S+) (\S+) (\S+)"
    r" approach (\S+) (\S+) (\S+) binormal (\S+) (\S+) (\S+)"
)
CANDIDATES = re.compile(r"grasp candidates within workspace and gripper width: (\d+)")


class GpdFailed(Exception):
    """No coplanar grasp: the caller falls back to the ring detector."""


def clouds_from_frames(camera, n=FRAMES, timeout=3.0, checkpoint=lambda: None):
    """(each frame's points (N, 3) in the arm's base frame, the camera's position) from `n` new wrist frames. The
    wait is cut into FRAME_WAIT_S slices with `checkpoint()` (the action's ctx.checkpoint) between them, so Stop
    is not held up by a stalled camera."""
    K = camera.intrinsics()
    clouds, after, cam_t = [], camera.stamp, None
    deadline = time.monotonic() + timeout
    while len(clouds) < n and time.monotonic() < deadline:
        checkpoint()
        frame = camera.frame(min(FRAME_WAIT_S, deadline - time.monotonic()), after)
        if frame is None:
            continue
        after = camera.stamp
        R, cam_t = camera.pose_in_base(camera.stamp)
        clouds.append(depth_to_points(frame[1], K, R, cam_t))
    if len(clouds) < n:
        raise GpdFailed(f"{len(clouds)}/{n} wrist depth frames in {timeout:.0f} s")
    return clouds, cam_t


def depth_to_points(dm, K, R, t, stride=STRIDE):
    """A depth image (metres) back-projected and put in the base frame by the camera pose (R, t)."""
    fx, fy, cx, cy = K
    v, u = np.mgrid[0 : dm.shape[0] : stride, 0 : dm.shape[1] : stride]
    z = dm[::stride, ::stride]
    ok = (z > DEPTH_MIN) & (z < DEPTH_MAX)
    u, v, z = u[ok], v[ok], z[ok]
    return np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=1) @ R.T + t


def crop(P, c):
    """The container's points: within CROP_R_M of `c` (horizontally), above the table, the largest connected group
    (VOXEL_M). Returns (points, table z)."""
    r = np.linalg.norm(P[:, :2] - np.asarray(c)[:2], axis=1)
    ring = P[(r > CROP_R_M) & (r < CROP_R_M + TABLE_RING_M), 2]
    inside = P[r <= CROP_R_M]
    if len(inside) < MIN_POINTS:
        raise GpdFailed(f"{len(inside)} points round the container")
    table = float(np.median(ring)) if len(ring) > 50 else float(np.percentile(inside[:, 2], 5))
    keep = (inside[:, 2] > table + ABOVE_TABLE_M) & (inside[:, 2] < table + MAX_HEIGHT_M)
    if keep.sum() < MIN_POINTS:
        raise GpdFailed(f"{int(keep.sum())} container points above the table (at {table:.3f} m)")
    P = inside[keep]
    ijk = np.floor((P - P.min(0)) / VOXEL_M).astype(int)
    occ = np.zeros(ijk.max(0) + 1, bool)
    occ[tuple(ijk.T)] = True
    lab, n = label(occ, structure=np.ones((3, 3, 3), bool))
    if n > 1:
        k = lab[tuple(ijk.T)]
        P = P[k == np.argmax(np.bincount(k)[1:]) + 1]
    return P, table


def config(workdir, cam_pos, heading, lo, hi, threads=None, samples=None, samples_file=""):
    """GPD's config (and its hand file) for the cloud's bounds lo..hi, written to `workdir`; its path. A hand's
    position is its palm, behind the fingertips: the grasps' workspace reaches GRASP_MARGIN_M past the cloud."""
    threads = THREADS if threads is None else threads
    samples = SAMPLES if samples is None else samples
    hand = os.path.join(workdir, "hand.cfg")
    with open(hand, "w") as f:
        f.write(
            f"finger_width = {FINGER_WIDTH_M}\nhand_outer_diameter = {HAND_OUTER_M}\nhand_depth = {HAND_DEPTH_M}\n"
            f"hand_height = {HAND_HEIGHT_M}\ninit_bite = 0.01\n"
        )
    ws = " ".join(f"{v:.4f}" for pair in zip(lo, hi, strict=False) for v in pair)
    glo, ghi = np.asarray(lo) - [GRASP_MARGIN_M, GRASP_MARGIN_M, 0.0], np.asarray(hi) + GRASP_MARGIN_M
    ws_grasps = " ".join(f"{v:.4f}" for pair in zip(glo, ghi, strict=False) for v in pair)
    keys = {
        "hand_geometry_filename": hand,
        "image_geometry_filename": os.path.join(GPD_DIR, "cfg", "image_geometry_15channels.cfg"),
        "weights_file": os.path.join(GPD_DIR, "models", "lenet", "15channels", "params") + "/",
        "voxelize": 1,
        "voxel_size": 0.003,
        "remove_outliers": 1,
        "workspace": ws,
        "camera_position": " ".join(f"{v:.4f}" for v in cam_pos),
        "sample_above_plane": 0,
        "num_samples": samples,
        "num_threads": threads,
        "nn_radius": 0.01,
        "num_orientations": 16,
        "num_finger_placements": 10,
        "hand_axes": 2,
        "deepen_hand": 1,
        "friction_coeff": 20,
        "min_viable": 6,
        "min_aperture": 0.0,
        "max_aperture": MAX_APERTURE_M,
        "workspace_grasps": ws_grasps,
        "filter_approach_direction": 1,
        "direction": f"{heading[0]:.4f} {heading[1]:.4f} 0",
        "thresh_rad": DIRECTION_TOL_RAD,
        "min_inliers": 0,
        "num_selected": 5000,  # every grasp: GPD ranks the side pinches last, the coplanar filter picks
    }
    if samples_file:
        keys["samples_file"] = samples_file
    keys.update({f"plot_{k}": 0 for k in ("normals", "samples", "candidates", "filtered_candidates")})
    keys.update({f"plot_{k}": 0 for k in ("valid_grasps", "clustered_grasps", "selected_grasps")})
    path = os.path.join(workdir, "gpd.cfg")
    with open(path, "w") as f:
        f.write("".join(f"{k} = {v}\n" for k, v in keys.items()))
    return path


def write_pcd(path, P):
    with open(path, "w") as f:
        f.write(
            "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
            f"WIDTH {len(P)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(P)}\nDATA ascii\n"
        )
        np.savetxt(f, P, fmt="%.5f")


def parse(text):
    """detect_grasps' output: (grasps: dicts of score, width, pos, approach, binormal; the candidate count)."""
    grasps = []
    for line in text.splitlines():
        m = GRASP.match(line)
        if m:
            v = [float(x) for x in m.groups()]
            grasps.append(dict(score=v[0], width=v[1], pos=np.array(v[2:5]), a=np.array(v[5:8]), b=np.array(v[8:11])))
    m = CANDIDATES.search(text)
    return grasps, int(m.group(1)) if m else 0


def plane_samples(P, anchor, heading, band=SAMPLE_BAND_M):
    """The cloud's points within `band` of the gripper's plane (through `anchor`, along `heading`)."""
    n = np.array([-heading[1], heading[0], 0.0])
    return P[np.abs((P - anchor) @ n) < band]


def run_gpd(P, cam_pos, heading, threads=None, samples=None, checkpoint=lambda: None):
    """GPD on cloud `P` (round the points `samples`, or points sampled from the whole cloud): (grasps, candidate
    count). GpdFailed when it is not there, fails or runs past TIMEOUT_S. `checkpoint()` (the action's
    ctx.checkpoint) is called every POLL_S while it runs: a cancel it raises kills GPD and propagates."""
    if not os.access(BIN, os.X_OK):
        raise GpdFailed(f"{BIN} not found")
    lo, hi = P.min(0) - 0.02, P.max(0) + 0.02
    with tempfile.TemporaryDirectory(prefix="gpd_") as d:
        pcd = os.path.join(d, "cloud.pcd")
        write_pcd(pcd, P)
        sfile = ""
        if samples is not None:
            sfile = os.path.join(d, "samples.txt")
            np.savetxt(sfile, samples, fmt="%.5f")
        cfg = config(d, cam_pos, heading, lo, hi, threads, samples_file=sfile)
        log = os.path.join(d, "out.txt")
        with open(log, "w") as f:
            # GPD's classifier hard-codes 4 OpenMP threads: the limit bounds them to `threads` as well
            env = {**os.environ, "OMP_THREAD_LIMIT": str(THREADS if threads is None else threads)}
            proc = subprocess.Popen([BIN, cfg, pcd], stdout=f, stderr=subprocess.STDOUT, env=env)
            deadline = time.monotonic() + TIMEOUT_S
            try:
                while proc.poll() is None:
                    if time.monotonic() > deadline:
                        raise GpdFailed(f"GPD took over {TIMEOUT_S:.0f} s")
                    checkpoint()
                    time.sleep(POLL_S)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        with open(log) as f:
            text = f.read()
    if proc.returncode != 0:
        raise GpdFailed(f"GPD exited {proc.returncode}: {text[-200:]}")
    return parse(text)


def coplanar(grasps, anchor, heading):
    """The grasps in the gripper's plane (through `anchor`, along the horizontal `heading`), nearest along the
    heading first, then the most level, then GPD's score. Each gets off_plane_m, ahead_m, elev_deg."""
    h = np.array([heading[0], heading[1], 0.0])
    n = np.cross([0.0, 0.0, 1.0], h)  # the plane's normal: horizontal, across the heading
    out = []
    for g in grasps:
        off = float((g["pos"] - anchor) @ n)
        a_out = np.degrees(np.arcsin(min(1.0, abs(float(g["a"] @ n)))))
        b_out = np.degrees(np.arcsin(min(1.0, abs(float(g["b"] @ n)))))
        if abs(off) < PLANE_TOL_M and a_out < APPROACH_TOL_DEG and b_out < CLOSING_TOL_DEG:
            elev = float(np.degrees(np.arcsin(np.clip(g["a"][2], -1, 1))))
            out.append(dict(g, off_plane_m=off, ahead_m=float((g["pos"] - anchor) @ h), elev_deg=elev))
    return sorted(out, key=lambda g: (round(g["ahead_m"], 2), abs(g["elev_deg"]) // 5, -g["score"]))


def edge_point(P, g, anchor, heading):
    """The brim's edge where grasp `g` holds it: the nearest (along the heading) of the cloud's points between its
    fingers, in the gripper's plane, at their median height there. None when no point is there."""
    h = np.array([heading[0], heading[1], 0.0])
    n = np.cross([0.0, 0.0, 1.0], h)
    d = P - anchor
    s, lat = d @ h, d @ n
    gs = float((g["pos"] - anchor) @ h)
    between = (
        (np.abs(lat) < HAND_HEIGHT_M / 2)
        & (np.abs(P[:, 2] - g["pos"][2]) < g["width"] / 2 + 0.01)
        & (s > gs - 0.005)
        & (s < gs + HAND_DEPTH_M + 0.01)
    )
    if between.sum() < 5:
        return None
    se = float(np.percentile(s[between], 5))
    z = float(np.median(P[between & (s < se + 0.01), 2]))
    return np.array([anchor[0] + h[0] * se, anchor[1] + h[1] * se, z])


def detect(camera, container, anchor, yaw_deg, threads=None, checkpoint=lambda: None):
    """The brim's grasp point (base frame) by GPD, in the gripper's plane through `anchor` (the tool at the view)
    along `yaw_deg`, and the evidence. GPD runs once, on the FRAMES frames merged; the chosen grasp's brim edge is
    then found in each frame, and the frames must agree to AGREE_M (the median is the point). Otherwise the next
    coplanar grasp is tried. GpdFailed when none holds."""
    t0 = time.monotonic()
    heading = np.array([np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))])
    frames, cam_t = clouds_from_frames(camera, checkpoint=checkpoint)
    C, table = crop(np.vstack(frames), container)
    per_frame = [_like(F, C) for F in frames]
    anchor = np.asarray(anchor, dtype=float)
    S = plane_samples(C, anchor, heading)
    if len(S) < 20:
        raise GpdFailed(f"{len(S)} container points in the gripper's plane")
    grasps, candidates = run_gpd(C, cam_t, heading, threads, S, checkpoint)
    kept = coplanar(grasps, anchor, heading)
    spreads = []
    for g in kept:
        edges = [edge_point(F, g, anchor, heading) for F in per_frame]
        if any(e is None for e in edges):
            continue
        edges = np.array(edges)
        edge = np.median(edges, axis=0)
        spread = float(np.max(np.linalg.norm(edges - edge, axis=1)))
        spreads.append(spread)
        if spread > AGREE_M or np.linalg.norm(edge[:2] - np.asarray(container)[:2]) >= CROP_R_M:
            continue
        return edge, {
            "points": len(C),
            "table_z": table,
            "candidates": candidates,
            "selected": len(grasps),
            "coplanar": len(kept),
            "score": g["score"],
            "width_m": g["width"],
            "off_plane_m": g["off_plane_m"],
            "approach_elev_deg": g["elev_deg"],
            "spread_m": spread,
            "time_s": time.monotonic() - t0,
        }
    why = f", the frames' edges {min(spreads) * 1000:.0f} mm apart at best" if spreads else ""
    raise GpdFailed(f"no coplanar grasp ({len(grasps)} of {candidates} candidates selected, {len(kept)} coplanar{why})")


def _like(F, C):
    """One frame's points that fall in the merged, cropped cloud `C`'s voxels (VOXEL_M): its container points, no
    table and no fingers."""
    o = C.min(0)
    key = lambda X: [tuple(k) for k in np.floor((X - o) / VOXEL_M).astype(int)]  # noqa: E731
    keep = set(key(C))
    return F[np.array([k in keep for k in key(F)], dtype=bool)] if len(F) else F
