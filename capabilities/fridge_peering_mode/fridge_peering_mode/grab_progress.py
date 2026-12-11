"""The grab's progress on the feed (reviewer round 3, (b)): a grab must never look stalled.

From the Grab press until the item is carried home the feed (shelf_io.ShelfFeed) stays on the live
wrist camera and draws, over whatever screen the grab shows:

    reticle     a ring on the item (Reach and Grasp; carried, it is in the fingers), projected every
                frame from the camera's pose at that frame's
                stamp (TF), so it grows as the camera closes in. Projected in the engine (one item's
                8 corners: microseconds), drawn in the render worker like every layer: the worker
                only draws, so a live pose costs it nothing (Reticle is a picklable layer).
    the steps   Reach -> Grasp -> Carry, the toolkit's Checklist (done ticks, the current step's
                spinner) at the image's top-left
    the ETA     the current step's time left, the toolkit's WaitPill at the image's foot ("Reach ·
                4 s left"), counting down every frame. Exact (no "~") while a planned trajectory
                runs: its duration as sent (move_guard's check sees every trajectory with its
                seconds; GrabTracker.move). Between trajectories (the grasp's look, IK, its
                force-guarded streams, whose length nobody plans) the step's measured typical
                length less its elapsed time, with "~"; past that, "a moment".

Steps: Reach from the press (the drive-in, if any, and the move out to the pre-look pose); Grasp
from the strategy's first step at the pre-look (base_follow's _grab_phase); Carry from the
gripper's close (the back-off guide: io.show_backoff). While the user backs the chair out the
back-off guide's cm count stands in for the ETA (nobody can plan the user's driving); the carry's
own trajectory brings it back.

A banner ("Resuming…", the toolkit's StatusPill: a SUCCESS tick on slate) shows from the moment a
drive guide's chair stops in its band until the arm's next step starts (at most BANNER_S), so the
hand-over from the user's driving to the arm's motion is never a silent pause.

Perceived speed (reviewer-10): where the arm sits still the pill says what the robot is doing.

    doing       a sub-phase label in place of the step's name ("Plotting path…", "Finding blue
                handle…", "Planning handle grasp…", "Re-checking item…"), with the scan line
                swept over the image while the camera is being read (SAM 3, the brim detector);
                cleared by the next trajectory, the next step or the hold
    preview     the candidate paths the grab is trying, projected on the live wrist feed (the
                camera at the look-at looks down the approach corridor): a marching dashed line
                while one is checked ("Checking path 2/4…"), the one refused fading out under a
                short reason ("Near lap · trying 3/4"), the one taken solid ("Path clear")
                then a faint rail the arm follows; chips (one dot per candidate) for a search
                whose moves are behind the camera (the carry's turns). The engine passes a few
                tool points in arm_mount (FK it has already done) with a lock swap; the feed
                projects them every frame with that frame's camera pose (PathPreview, a picklable
                layer). Read-only: nothing here changes what is planned or sent.

Per-route typical lengths (TYPICAL_BY_ROUTE): the merged flow_timing (12-09, int/out/final): Reach
from the press (its compute and the move out), Grasp from the move out's end to the raise, Carry
the carry home.

GrabTracker is the state (thread-safe: the engine's threads write, the feed's thread reads); it
draws nothing. Pure: numpy and the toolkit, no ROS.
"""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from ramms_ui_tools import style
from ramms_ui_tools.parking import StatusPill
from ramms_ui_tools.progress import BOTTOM, TOP, Checklist, WaitPill
from ramms_ui_tools.render import Z_BOXES

from . import items as itm

REACH, GRASP, CARRY = "reach", "grasp", "carry"
STEP_IDS = (REACH, GRASP, CARRY)
STEPS = ("Reach", "Grasp", "Carry")  # the Checklist's words
# each step's typical length (s), for the parts no trajectory plans, per grab (shelf_grab.CAN, CUP,
# TAKE_OUT): the merged flow_timing (int/out/final/flow_timing.json, 12-09): Reach the press's
# compute + the move out (can 0.67 + 7.82, cup 1.37 + 6.04, container 2.88 + 8.20), Grasp the move
# out's end to the raise (can's push, close, raise; the cup's look, handle find, arm shape, insert,
# lock, lift; the container's take-out plan and moves), Carry the carry home. Only used between
# trajectories: a planned one's own seconds win. (Snorlax 12-09's baseline medians, 17.0 / 17.6 /
# 6.7, were before the speed work: a 6.5 s can grasp read "~18 s left".)
TYPICAL_BY_ROUTE = {
    "can": {REACH: 8.5, GRASP: 6.6, CARRY: 8.4},
    "cup_handle": {REACH: 7.4, GRASP: 23.3, CARRY: 7.3},
    "take_out": {REACH: 11.1, GRASP: 11.3, CARRY: 6.3},
}
TYPICAL_S = {REACH: 8.5, GRASP: 11.3, CARRY: 7.3}  # a grab of no known route: the routes' medians
BANNER_S = 4.0  # "Resuming…" stays at most this long when no step follows
RESUMING = "Resuming…"
Z_RETICLE = Z_BOXES + 1  # over the boxes, under the bands and the pills
Z_PATH = Z_BOXES + 0.5  # a path preview: over the boxes, under the reticle
Z_MODEL = Z_BOXES - 0.5  # 3D fridge model wireframe: under item boxes and reticle
Z_MASK = Z_BOXES + 0.25  # YOLO/YOLOE/SAM3 segmentation mask: over boxes, under reticle

# ---- perceived speed (reviewer-10): what the robot is doing while the arm is still
PLOTTING = "Planning…"
RECHECKING = "Checking…"
LOOK_LABELS = {
    "cup_handle": "Finding handle…",
    "take_out": "Finding rim…",
    "can": "Aligning…",
}
# the path preview's states (GrabTracker.preview)
TRYING, REJECTED, ACCEPTED, RAIL = "trying", "rejected", "accepted", "rail"
PREVIEW_STATES = (TRYING, REJECTED, ACCEPTED, RAIL)
PREVIEW_PTS = 16  # tool points kept of a candidate (downsampled)
NEAR_M = 0.08  # a path is clipped where it comes nearer the camera than this (its near plane)
REJECT_S = 0.35  # a refused candidate fades out over this
REJECT_LABEL_S = 0.8  # ... its reason stays in the pill at least this long (four words, read)
ACCEPT_S = 0.4  # the candidate taken: solid, "Path clear", for this long; then a rail
RAIL_ALPHA = 0.45  # the rail's opacity
RAIL_EASE_S = 0.25  # solid to rail over this
MARCH_PX_S = 60.0  # the trying dashes march toward the item this fast (px at 720)
DASH_PX, GAP_PX = 20.0, 14.0  # the dashes (px at 720)
PATH_CLEAR = ""


def short_reason(why: str) -> str:
    """Two or three words for a refused candidate, from its why (the body check's "<link> 2.0 cm
    from <body> (needs ...)", the IK's, the planner's): "Near lap", "Near forearm", "Out of
    reach", ... The full why is logged."""
    w = str(why).lower()
    body = re.findall(r"cm from ([^(;]+)", w)  # what the arm came too near (not the arm's link)
    for part in body:
        for keys, words in (
            (("forearm",), "Near forearm"),
            (("lap",), "Near lap"),
            (("seat",), "Near seat"),
            (("person", "user", "torso", "head", "knee", "leg", "chest"), "Near you"),
        ):
            if any(k in part for k in keys):
                return words
    if body:
        return "Too tight"
    for keys, words in (
        (("past the guided", "no local ik", "no ik", "can't reach", "out of reach"),
         "Out of reach"),
        (("jump", "flip", "free-spinning"), "Joint flip"),
        (("limit",), "Joint limit"),
        (("curobo", "no plan"), "No plan"),
        (("fridge", "wall", "shelf", "door", "collid", "clear"), "Too tight"),
    ):  # fmt: skip
        if any(k in w for k in keys):
            return words
    return "Blocked"


def drive_badge(excess_m: float) -> str:
    """The badge on the label of an item the route cache found `excess_m` past the guided route's
    reach (P5(b)): the cm the chair drives in (the refusal's own number, routes.plan's why)."""
    return f"drive +{max(1, round(float(excess_m) * 100.0))} cm"


def phase_label(phase: str, message: str = "") -> tuple | None:
    """(label, sweep) for a strategy's progress(phase, message) as the pipeline sees it: the
    label for the still parts of a grasp ("Finding rim…", "Planning handle grasp…"), sweep true
    while a detector reads the camera; ("", False) for a moving phase (its trajectory's ETA says
    it); None for a phase it doesn't know (leave the pill as it is)."""
    m = str(message).lower()
    if phase == "detect":
        return "Finding rim…" if "brim" in m or "rim" in m else "Looking at it…", True
    if phase == "plan":
        if "handle" in m:
            return "Planning handle grasp…", False
        if "take-out" in m or "take out" in m:
            return "Planning take-out…", False
        if "brim" in m or "rim" in m:
            return "Planning rim grasp…", False
        return "Planning grasp…", False
    if phase in ("approach", "grasp", "raise", "lift"):
        return "", False
    return None


def project_path(pts_S, T_cam_S, K, near: float = NEAR_M) -> tuple:
    """The 3D polyline pts_S (N x 3, arm_mount) on an image whose camera is at T_cam_S (S to the
    optical frame) with intrinsics K: ((u, v), ...) runs in source px, the polyline clipped where
    it comes nearer the camera than `near` (m; a segment crossing it cut there, so a path from
    behind the camera starts at the image's edge). () when nothing is in front."""
    P = np.asarray(pts_S, dtype=float).reshape(-1, 3)
    if len(P) < 2:
        return ()
    T = np.asarray(T_cam_S, dtype=float)
    C = P @ T[:3, :3].T + T[:3, 3]
    runs, run = [], []
    for a, b in zip(C[:-1], C[1:]):  # noqa: B905 -- equal lengths
        za, zb = float(a[2]), float(b[2])
        if za < near and zb < near:
            if len(run) > 1:
                runs.append(run)
            run = []
            continue
        if za < near:  # entering: cut at the plane
            a = a + (b - a) * ((near - za) / (zb - za))
        if zb < near:  # leaving
            b = a + (b - a) * ((near - float(a[2])) / (zb - float(a[2])))
        if not run:
            run = [a]
        run.append(b)
        if zb < near:
            runs.append(run)
            run = []
    if len(run) > 1:
        runs.append(run)
    out = []
    lim = 2.0e4  # px: cv2's anti-aliased lines take coordinates under 2^15
    for r in runs:
        Q = np.asarray(r, dtype=float)
        u = np.clip(K[0, 0] * Q[:, 0] / Q[:, 2] + K[0, 2], -lim, lim)
        v = np.clip(K[1, 1] * Q[:, 1] / Q[:, 2] + K[1, 2], -lim, lim)
        out.append(tuple((float(x), float(y)) for x, y in zip(u, v)))  # noqa: B905
    return tuple(out)


def _resample(pts: np.ndarray, step: float) -> tuple:
    """(points every `step` px along the polyline, their arc lengths)."""
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(d)]
    if s[-1] <= 0.0:
        return pts[:1], s[:1]
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1), t


@dataclass(frozen=True)
class FridgeModelLayer:
    """3D fridge carcass & ceiling wireframe projected onto the wrist feed (picklable for the
    off-process render worker). `wall_runs` are ((u, v), ...) source-px polylines for the walls/
    floor/back; `ceiling_runs` highlight the modelled fridge ceiling plane (`top` inner face) so the
    user can verify its alignment by eye."""

    wall_runs: tuple
    ceiling_runs: tuple
    ceiling_tag: tuple | None = None  # (u, v) source px for "FRIDGE CEILING" label
    prominent: bool = False
    z: float = Z_MODEL

    def draw(self, canvas, layout) -> None:
        if not self.wall_runs and not self.ceiling_runs:
            return
        w_alpha = 0.65 if self.prominent else 0.38
        c_alpha = 0.90 if self.prominent else 0.68
        shift = 4
        k = float(1 << shift)

        def draw_runs(runs, color_rgb, width_px, alpha):
            segs = []
            for r in runs:
                P = np.array([layout.to_frame(p) for p in r], dtype=float)
                if len(P) > 1:
                    segs.append(np.round(P * k).astype(np.int32))
            if not segs:
                return
            overlay = canvas.img.copy()
            cv2.polylines(
                overlay,
                segs,
                False,
                canvas.c(color_rgb),
                max(1, canvas.px(width_px)),
                cv2.LINE_AA,
                shift,
            )
            cv2.addWeighted(
                overlay, float(alpha), canvas.img, 1.0 - float(alpha), 0.0, dst=canvas.img
            )

        if self.wall_runs:
            draw_runs(self.wall_runs, style.ROLE_PROGRESS, 2 if self.prominent else 1.5, w_alpha)
        if self.ceiling_runs:
            draw_runs(self.ceiling_runs, style.ROLE_SELECTED, 3 if self.prominent else 2, c_alpha)
        if self.ceiling_tag is not None:
            px, py = layout.to_frame(self.ceiling_tag)
            x, y = int(round(px)), int(round(py))
            ax0, ay0, ax1, ay1 = layout.area
            if ax0 + 10 < x < ax1 - 10 and ay0 + 10 < y < ay1 - 10:
                label = "FRIDGE CEILING"
                fs = canvas.px(13)
                tw, th = canvas.text_size(label, fs)
                pad_x, pad_y = canvas.px(6), canvas.px(3)
                rx0 = max(ax0 + 4, min(ax1 - tw - 2 * pad_x - 4, x - tw // 2 - pad_x))
                ry0 = max(ay0 + 4, min(ay1 - th - 2 * pad_y - 4, y - th - 2 * pad_y - canvas.px(4)))
                canvas.round_rect(
                    rx0,
                    ry0,
                    rx0 + tw + 2 * pad_x,
                    ry0 + th + 2 * pad_y,
                    canvas.px(4),
                    style.ROLE_SURFACE,
                )
                canvas.text(label, rx0 + pad_x, ry0 + pad_y, fs, style.ROLE_SELECTED)


def fridge_model_layer(front, cfg, T_cam_S, K, prominent: bool = False) -> FridgeModelLayer | None:
    """Project the fridge's modelled opening, walls, back, and inner ceiling onto the image."""
    if front is None or T_cam_S is None or K is None:
        return None
    from .obstacles import front_axes

    try:
        n, a, up = front_axes(front)
        o = np.asarray(front["origin"], dtype=float)
        hw = float(front["width"]) / 2.0
        hh = float(front["height"]) / 2.0
        wall = float((cfg or {}).get("obstacle_wall_m", 0.04))
        depth = float((cfg or {}).get("obstacle_body_depth_m", 0.45))
    except Exception:  # noqa: BLE001 -- picture only
        return None

    iw, ih = max(0.05, hw - wall), max(0.05, hh - wall)
    d_in = max(0.10, depth - wall)

    def pt(dn, da, dz):
        return o + n * dn + a * da + up * dz

    # Inner cavity corners: front (dn=0) and back (dn=d_in)
    f_bl, f_br = pt(0.0, iw, -ih), pt(0.0, -iw, -ih)
    f_tl, f_tr = pt(0.0, iw, ih), pt(0.0, -iw, ih)
    b_bl, b_br = pt(d_in, iw, -ih), pt(d_in, -iw, -ih)
    b_tl, b_tr = pt(d_in, iw, ih), pt(d_in, -iw, ih)

    wall_segs = [
        [f_bl, f_br],
        [f_bl, f_tl],
        [f_br, f_tr],
        [b_bl, b_br],
        [b_bl, b_tl],
        [b_br, b_tr],
        [f_bl, b_bl],
        [f_br, b_br],
    ]
    ceil_segs = [
        [f_tl, f_tr],
        [b_tl, b_tr],
        [f_tl, b_tl],
        [f_tr, b_tr],
    ]
    wall_runs = []
    for seg in wall_segs:
        wall_runs.extend(project_path(np.asarray(seg), T_cam_S, K))
    ceil_runs = []
    for seg in ceil_segs:
        ceil_runs.extend(project_path(np.asarray(seg), T_cam_S, K))
    if not wall_runs and not ceil_runs:
        return None
    # Label at front-center of the modelled ceiling plane
    tag_pt = None
    tag_runs = project_path(np.asarray([pt(0.0, 0.0, ih), pt(0.02, 0.0, ih)]), T_cam_S, K)
    if tag_runs and tag_runs[0]:
        tag_pt = tag_runs[0][0]
    return FridgeModelLayer(tuple(wall_runs), tuple(ceil_runs), tag_pt, prominent=prominent)


# Robotiq 2F-85 open geometry in arm_tool_frame (x = jaw opening axis, z = approach axis;
# arm_robotiq_85_base_link is at z = -0.120 m in arm_tool_frame per gen_1_5_arm.urdf).
_GRIPPER_PARTS = (
    ("palm", (-0.038, 0.038), (-0.038, 0.038), (-0.120, -0.045)),
    ("left jaw", (0.032, 0.068), (-0.014, 0.014), (-0.068, -0.020)),
    ("left tip", (0.038, 0.056), (-0.013, 0.013), (-0.022, 0.030)),
    ("right jaw", (-0.068, -0.032), (-0.014, 0.014), (-0.068, -0.020)),
    ("right tip", (-0.056, -0.038), (-0.013, 0.013), (-0.022, 0.030)),
)
_RISK_SAFE_RGB = (60, 215, 245)
_RISK_RED_RGB = (255, 50, 50)
_RISK_WALL_RGB = (255, 85, 85)


@dataclass(frozen=True)
class GripperRiskLayer:
    """3D Robotiq 2F-85 composite projected onto the live camera feed showing planned gripper
    placement over the target object, with colliding / tight links highlighted in red so the
    user can inspect false-positive wall flags and decide whether to continue."""

    safe_polys: tuple  # tuple of ((u, v), ...) 2D convex hull polygons in source px
    risk_polys: tuple  # colliding / tight gripper links drawn in bright red
    wall_polys: tuple  # colliding wall face polygons drawn in translucent red
    hotspot: tuple | None = None  # (u, v) source px of closest gripper-wall contact
    label: str = ""
    z: float = Z_RETICLE + 2

    def draw(self, canvas, layout) -> None:
        if not self.safe_polys and not self.risk_polys and not self.wall_polys:
            return

        def draw_polys(polys, rgb, fill_alpha, edge_px):
            pts_list = []
            for poly in polys:
                P = np.array([layout.to_frame(p) for p in poly], dtype=np.float32)
                if len(P) >= 3:
                    pts_list.append(np.round(P).astype(np.int32))
            if not pts_list:
                return
            col = canvas.c(rgb)
            overlay = canvas.img.copy()
            cv2.fillPoly(overlay, pts_list, col)
            cv2.addWeighted(
                overlay, float(fill_alpha), canvas.img, 1.0 - float(fill_alpha), 0.0, dst=canvas.img
            )
            cv2.polylines(canvas.img, pts_list, True, col, max(1, canvas.px(edge_px)), cv2.LINE_AA)

        if self.wall_polys:
            draw_polys(self.wall_polys, _RISK_WALL_RGB, 0.20, 2)
        if self.safe_polys:
            draw_polys(self.safe_polys, _RISK_SAFE_RGB, 0.28, 2)
        if self.risk_polys:
            draw_polys(self.risk_polys, _RISK_RED_RGB, 0.58, 3)

        if self.hotspot is not None:
            hx, hy = layout.to_frame(self.hotspot)
            cx, cy = int(round(hx)), int(round(hy))
            ax0, ay0, ax1, ay1 = layout.area
            if ax0 <= cx <= ax1 and ay0 <= cy <= ay1:
                red = canvas.c(_RISK_RED_RGB)
                white = canvas.c(style.WHITE)
                cv2.circle(canvas.img, (cx, cy), canvas.px(12), white, canvas.px(4), cv2.LINE_AA)
                cv2.circle(canvas.img, (cx, cy), canvas.px(12), red, canvas.px(2), cv2.LINE_AA)
                cv2.circle(canvas.img, (cx, cy), canvas.px(4), red, -1, cv2.LINE_AA)
                if self.label:
                    fs = canvas.px(14)
                    tw, th = canvas.text_size(self.label, fs)
                    px, py = canvas.px(8), canvas.px(4)
                    rx0 = max(ax0 + 6, min(ax1 - tw - 2 * px - 6, cx - tw // 2 - px))
                    ry0 = max(ay0 + 6, min(ay1 - th - 2 * py - 6, cy - th - 2 * py - canvas.px(16)))
                    canvas.round_rect(
                        rx0,
                        ry0,
                        rx0 + tw + 2 * px,
                        ry0 + th + 2 * py,
                        canvas.px(6),
                        style.ROLE_SURFACE,
                    )
                    canvas.text(self.label, rx0 + px, ry0 + py, fs, _RISK_RED_RGB)


def _project_hull_2d(pts_S: np.ndarray, T_cam_S: np.ndarray, K: np.ndarray) -> tuple | None:
    """Project 3D points in arm_mount onto the camera and return their 2D convex hull polygon."""
    C = np.asarray(pts_S, dtype=float) @ T_cam_S[:3, :3].T + T_cam_S[:3, 3]
    in_front = C[:, 2] >= NEAR_M
    if int(np.sum(in_front)) < 3:
        return None
    Q = C[in_front]
    lim = 2.0e4
    u = np.clip(K[0, 0] * Q[:, 0] / Q[:, 2] + K[0, 2], -lim, lim)
    v = np.clip(K[1, 1] * Q[:, 1] / Q[:, 2] + K[1, 2], -lim, lim)
    uv = np.column_stack([u, v]).astype(np.float32)
    hull = cv2.convexHull(uv).reshape(-1, 2)
    if len(hull) < 3:
        return None
    return tuple((float(p[0]), float(p[1])) for p in hull)


def _box_corners_S(box: dict) -> np.ndarray:
    """8 corners (8x3) of a set_obstacles box dict in arm_mount."""
    from scipy.spatial.transform import Rotation

    c = np.asarray(box["position"], dtype=float)
    h = np.asarray(box["dims"], dtype=float) / 2.0
    R = Rotation.from_euler("xyz", box.get("rpy_deg", (0.0, 0.0, 0.0)), degrees=True).as_matrix()
    signs = np.array(
        [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float
    )
    return c[None] + (signs * h[None]) @ R.T


def gripper_risk_layer(
    T_tool_S, risk_boxes, T_cam_S, K, label: str = "", risk_clear_m: float = 0.030
) -> GripperRiskLayer | None:
    """Build a picklable GripperRiskLayer projecting the planned 2F-85 gripper over the live
    object, highlighting links within `risk_clear_m` of `risk_boxes` (and always the closest
    link) in bright red."""
    if T_tool_S is None or T_cam_S is None or K is None:
        return None
    try:
        from .pre_grasp import box_distance

        T_tool = np.asarray(T_tool_S, dtype=float)
        T_cam = np.asarray(T_cam_S, dtype=float)
        K_mat = np.asarray(K, dtype=float)
        R_t, p_t = T_tool[:3, :3], T_tool[:3, 3]
        rboxes = list(risk_boxes or ())
    except Exception:  # noqa: BLE001 -- picture only
        return None

    part_data = []
    for name, (x0, x1), (y0, y1), (z0, z1) in _GRIPPER_PARTS:
        corners_local = np.array(
            [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=float
        )
        pts_S = p_t[None] + corners_local @ R_t.T
        min_d = math.inf
        best_pt = pts_S.mean(axis=0)
        for box in rboxes:
            ds = box_distance(box, pts_S)
            i = int(np.argmin(ds))
            if float(ds[i]) < min_d:
                min_d = float(ds[i])
                best_pt = pts_S[i]
        poly = _project_hull_2d(pts_S, T_cam, K_mat)
        part_data.append((name, min_d, best_pt, poly))

    if not any(p[3] is not None for p in part_data):
        return None

    closest = min(part_data, key=lambda p: p[1])
    safe_polys, risk_polys = [], []
    for name, min_d, _pt, poly in part_data:
        if poly is None:
            continue
        is_risk = (min_d < risk_clear_m) or (name == closest[0] and rboxes)
        (risk_polys if is_risk else safe_polys).append(poly)

    wall_polys = []
    for box in rboxes:
        wp = _project_hull_2d(_box_corners_S(box), T_cam, K_mat)
        if wp is not None:
            wall_polys.append(wp)

    hotspot = None
    hp = closest[2] @ T_cam[:3, :3].T + T_cam[:3, 3]
    if float(hp[2]) >= NEAR_M:
        hotspot = (
            float(K_mat[0, 0] * hp[0] / hp[2] + K_mat[0, 2]),
            float(K_mat[1, 1] * hp[1] / hp[2] + K_mat[1, 2]),
        )
    tag = label
    if not tag and rboxes and math.isfinite(closest[1]):
        tag = f"WALL RISK: {closest[0]} ({closest[1] * 1000:.0f} mm)"
    elif tag and rboxes and math.isfinite(closest[1]) and "mm" not in tag:
        tag = f"{tag} ({closest[0]} {closest[1] * 1000:.0f} mm)"
    return GripperRiskLayer(
        tuple(safe_polys), tuple(risk_polys), tuple(wall_polys), hotspot=hotspot, label=tag
    )


@dataclass(frozen=True)
class PathPreview:
    """A candidate path on the image (GrabTracker.preview, projected by the feed): `runs` of
    SOURCE px points from the gripper toward the item. TRYING: dashes marching toward the item
    (ROLE_PROGRESS on a dark edge: the system working); REJECTED: the dashes in the quieter text
    colour, fading out over REJECT_S; ACCEPTED: solid for ACCEPT_S, then easing into a RAIL (the
    same line at RAIL_ALPHA) the arm follows. A dot marks the end. No yellow (that is the item's,
    the reticle), no status colour on the image (STYLE_GUIDE.md): the words in the pill say it."""

    runs: tuple
    state: str = TRYING
    age_s: float = 0.0
    z: float = Z_PATH

    def alpha(self) -> float:
        if self.state == REJECTED:
            return max(0.0, 1.0 - self.age_s / REJECT_S)
        if self.state == RAIL:
            return RAIL_ALPHA
        if self.state == ACCEPTED and self.age_s > ACCEPT_S:
            f = min(1.0, (self.age_s - ACCEPT_S) / RAIL_EASE_S)
            return 1.0 - (1.0 - RAIL_ALPHA) * f
        return 1.0

    def draw(self, canvas, layout) -> None:
        a = self.alpha()
        if a <= 0.02 or not self.runs:
            return
        lines = []
        for r in self.runs:
            P = np.array([layout.to_frame(p) for p in r], dtype=float)
            if len(P) > 1:
                lines.append(P)
        if not lines:
            return
        allp = np.vstack(lines)
        pad = canvas.px(16)
        x0 = max(0, int(np.floor(allp[:, 0].min())) - pad)
        y0 = max(0, int(np.floor(allp[:, 1].min())) - pad)
        x1 = min(canvas.w, int(np.ceil(allp[:, 0].max())) + pad)
        y1 = min(canvas.h, int(np.ceil(allp[:, 1].max())) + pad)
        if x1 <= x0 or y1 <= y0:
            return
        roi = canvas.img[y0:y1, x0:x1]
        dst = roi if a >= 0.999 else roi.copy()
        ink = style.ROLE_TEXT_SECONDARY if self.state == REJECTED else style.ROLE_PROGRESS
        rail = self.state == RAIL or (self.state == ACCEPTED and self.age_s > ACCEPT_S)
        t = max(2, canvas.px(5))
        edge = 0 if rail else t + max(2, canvas.px(4))
        dash = self.state in (TRYING, REJECTED)
        shift = 4  # sub-pixel points: the dashes march smoothly
        k = float(1 << shift)
        dark, c = canvas.c(style.DARK_TEXT), canvas.c(ink)
        for P in lines:
            Q = P - (x0, y0)
            if dash:
                period = canvas.px(DASH_PX) + canvas.px(GAP_PX)
                pts, s = _resample(Q, max(1.0, canvas.px(3)))
                off = (self.age_s * canvas.px(MARCH_PX_S)) if self.state == TRYING else 0.0
                on = ((s - off) % period) < canvas.px(DASH_PX)
                segs, cur = [], []
                for p, o in zip(pts, on):  # noqa: B905
                    if o:
                        cur.append(p)
                    elif cur:
                        segs.append(cur)
                        cur = []
                if cur:
                    segs.append(cur)
                segs = [np.round(np.asarray(g) * k).astype(np.int32) for g in segs if len(g) > 1]
            else:
                segs = [np.round(Q * k).astype(np.int32)]
            if not segs:
                continue
            if edge:
                cv2.polylines(dst, segs, False, dark, edge, cv2.LINE_AA, shift)
            cv2.polylines(dst, segs, False, c, t, cv2.LINE_AA, shift)
        end = lines[-1][-1] - (x0, y0)
        ce = (int(round(end[0])), int(round(end[1])))
        r = max(3, canvas.px(7))
        if edge:
            cv2.circle(dst, ce, r + max(1, canvas.px(3)), dark, -1, cv2.LINE_AA)
        cv2.circle(dst, ce, r, c, -1, cv2.LINE_AA)
        if dst is not roi:
            cv2.addWeighted(dst, float(a), roi, 1.0 - float(a), 0.0, dst=roi)


@dataclass(frozen=True)
class Chips:
    """One dot per candidate of a search (GrabTracker.preview's k of n), on a slate pill just
    above the WaitPill: refused a hollow ring with a slash, the one being checked filled
    ROLE_PROGRESS, the one taken filled with a tick, the rest hollow. The words are in the pill
    ("Checking carry 2/5…"); the dots show how far through the search it is."""

    n: int
    k: int
    rejected: tuple = ()
    accepted: int | None = None
    top: bool = False  # under a WaitPill at the image's top (a chair guide holds the foot)
    z: float = Z_BOXES + 2

    def draw(self, canvas, layout) -> None:
        n = int(self.n)
        if n < 2:
            return
        ax0, _, ax1, ay1 = layout.area
        d, gap, pad = canvas.px(18), canvas.px(12), canvas.px(12)
        w = 2 * pad + n * d + (n - 1) * gap
        h = d + 2 * canvas.px(8)
        th = canvas.text_size("Ag", canvas.px(style.TEXT_MIN))[1]
        pill_h = th + 2 * canvas.px(9)  # the WaitPill's height (progress.WaitPill)
        x = (ax0 + ax1 - w) / 2.0
        if self.top:
            y = layout.area[1] + canvas.px(16) + pill_h + canvas.px(10)
        else:
            y = ay1 - canvas.px(22) - pill_h - canvas.px(10) - h
        canvas.round_rect(x, y, x + w, y + h, h // 2, style.ROLE_SURFACE)
        t = max(2, canvas.px(3))
        fill, ring = canvas.c(style.ROLE_PROGRESS), canvas.c(style.ROLE_TEXT_SECONDARY)
        white = canvas.c(style.WHITE)
        for i in range(n):
            cx = int(round(x + pad + i * (d + gap) + d / 2.0))
            cy = int(round(y + h / 2.0))
            r = d // 2
            if self.accepted is not None and i == self.accepted:
                cv2.circle(canvas.img, (cx, cy), r, fill, -1, cv2.LINE_AA)
                q = r * 0.55
                pts = np.array([(cx - q, cy), (cx - q * 0.3, cy + q * 0.7), (cx + q, cy - q * 0.6)])
                cv2.polylines(canvas.img, [np.round(pts).astype(np.int32)], False, white,
                              max(1, t - 1), cv2.LINE_AA)  # fmt: skip
            elif i in self.rejected:
                cv2.circle(canvas.img, (cx, cy), r - t // 2, ring, max(1, t - 1), cv2.LINE_AA)
                q = int(round(r * 0.6))
                cv2.line(canvas.img, (cx - q, cy + q), (cx + q, cy - q), ring, max(1, t - 1),
                         cv2.LINE_AA)  # fmt: skip
            elif i == self.k and self.accepted is None:
                cv2.circle(canvas.img, (cx, cy), r, fill, -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas.img, (cx, cy), r - t // 2, ring, max(1, t - 1), cv2.LINE_AA)


@dataclass(frozen=True)
class Reticle:
    """A ring on the grab's target, in SOURCE px (centre, radius), drawn over the image: a yellow
    ring (the selected item's colour: what the arm is going for) on a dark outline, four ticks
    pointing in and a dot at its centre. Not drawn when its centre is off the shown image."""

    center: tuple[float, float]
    radius: float
    z: float = Z_RETICLE

    MIN_R, MAX_R = 18, 300  # px at 720: never a dot, never past the image

    def draw(self, canvas, layout) -> None:
        cx, cy = layout.to_frame(self.center)
        if not layout.in_image((cx, cy)):
            return
        r = float(self.radius) * layout.scale[0]
        r = min(max(r, canvas.px(self.MIN_R)), canvas.px(self.MAX_R))
        t = max(2, canvas.px(4))
        o = t + max(2, canvas.px(3))  # the dark outline, so it reads on white shelves too
        c = (int(round(cx)), int(round(cy)))
        dark, ink = canvas.c(style.DARK_TEXT), canvas.c(style.ROLE_SELECTED)
        tick = max(canvas.px(10), int(r * 0.28))
        segs = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p0 = (int(round(cx + dx * (r + tick * 0.6))), int(round(cy + dy * (r + tick * 0.6))))
            p1 = (int(round(cx + dx * (r - tick * 0.4))), int(round(cy + dy * (r - tick * 0.4))))
            segs.append((p0, p1))
        rr = int(round(r))
        cv2.circle(canvas.img, c, rr, dark, o, cv2.LINE_AA)
        for p0, p1 in segs:
            cv2.line(canvas.img, p0, p1, dark, o, cv2.LINE_AA)
        cv2.circle(canvas.img, c, rr, ink, t, cv2.LINE_AA)
        for p0, p1 in segs:
            cv2.line(canvas.img, p0, p1, ink, t, cv2.LINE_AA)
        d = max(3, canvas.px(6))
        cv2.circle(canvas.img, c, d + max(1, canvas.px(2)), dark, -1, cv2.LINE_AA)
        cv2.circle(canvas.img, c, d, ink, -1, cv2.LINE_AA)


def reticle(item, front, T_cam_S, K, min_z: float = 0.02) -> Reticle | None:
    """The item's Reticle on an image whose camera is at T_cam_S (S to the optical frame) with
    intrinsics K: its centre projected, its radius half the larger side of its projected 3D box
    (or, that close, its half width at its centre's depth). None behind the camera."""
    T = np.asarray(T_cam_S, dtype=float)
    p = T[:3, :3] @ np.asarray(item.center, dtype=float) + T[:3, 3]
    if float(p[2]) < min_z:
        return None
    u = float(K[0, 0] * p[0] / p[2] + K[0, 2])
    v = float(K[1, 1] * p[1] / p[2] + K[1, 2])
    box = itm.project_box(item, front, T, K, min_z)
    if box is not None:
        r = 0.5 * max(box[2] - box[0], box[3] - box[1])
    else:
        r = float(K[0, 0]) * 0.5 * float(item.size[1]) / float(p[2])
    return Reticle((u, v), r)


@dataclass(frozen=True)
class SegMaskLayer:
    """Segmentation mask generated by YOLOE/YOLO/SAM3 drawn onto the user's wrist feed
    (picklable for the off-process render worker). `contours` are ((u, v), ...) source-px
    polygons."""

    contours: tuple
    label: str = ""
    clipped: bool = False
    alpha: float = 0.34
    z: float = Z_MASK

    def draw(self, canvas, layout) -> None:
        if not self.contours:
            return
        fill_rgb = (255, 165, 0) if self.clipped else (0, 225, 190)
        edge_rgb = (255, 200, 60) if self.clipped else (80, 255, 220)
        polys = []
        all_pts = []
        for poly in self.contours:
            P = np.array([layout.to_frame(p) for p in poly], dtype=float)
            if len(P) >= 3:
                Pi = np.round(P).astype(np.int32)
                polys.append(Pi)
                all_pts.append(Pi)
        if not polys:
            return
        overlay = canvas.img.copy()
        cv2.fillPoly(overlay, polys, canvas.c(fill_rgb))
        cv2.addWeighted(
            overlay, float(self.alpha), canvas.img, 1.0 - float(self.alpha), 0.0, dst=canvas.img
        )
        cv2.polylines(
            canvas.img, polys, True, canvas.c(edge_rgb), max(2, canvas.px(2.5)), cv2.LINE_AA
        )
        if self.label:
            pts = np.vstack(all_pts)
            x0, y0 = int(pts[:, 0].min()), int(pts[:, 1].min())
            x1 = int(pts[:, 0].max())
            cx = (x0 + x1) // 2
            ax0, ay0, ax1, ay1 = layout.area
            fs = canvas.px(14)
            text = f"{self.label} · CLIPPED" if self.clipped else self.label
            tw, th = canvas.text_size(text, fs)
            pad_x, pad_y = canvas.px(7), canvas.px(4)
            rx0 = max(ax0 + 4, min(ax1 - tw - 2 * pad_x - 4, cx - tw // 2 - pad_x))
            ry0 = max(ay0 + 4, min(ay1 - th - 2 * pad_y - 4, y0 - th - 2 * pad_y - canvas.px(6)))
            canvas.round_rect(
                rx0,
                ry0,
                rx0 + tw + 2 * pad_x,
                ry0 + th + 2 * pad_y,
                canvas.px(6),
                style.ROLE_SURFACE,
            )
            canvas.text(text, rx0 + pad_x, ry0 + pad_y, fs, edge_rgb)


def mask_to_contours(mask_bool, approx_px: float = 2.0) -> tuple:
    """Convert a 2D boolean mask into compact source-px polygon contours for SegMaskLayer."""
    if mask_bool is None:
        return ()
    m = (np.asarray(mask_bool) > 0).astype(np.uint8) * 255
    if m.ndim != 2 or not m.any():
        return ()
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:4]:
        if cv2.contourArea(c) < 25.0:
            continue
        simp = cv2.approxPolyDP(c, float(approx_px), True).reshape(-1, 2)
        if len(simp) >= 3:
            out.append(tuple((float(x), float(y)) for x, y in simp))
    return tuple(out)


@dataclass(frozen=True)
class GraspTargetLayer:
    """3D grasp aim point (and optional level -> grasp push arrow) projected onto the live wrist
    feed so the user can visually verify the aim point before and during the push."""

    target: tuple[float, float]
    start: tuple[float, float] | None = None
    label: str = "GRASP"
    z: float = Z_RETICLE + 0.5

    def draw(self, canvas, layout) -> None:
        tx, ty = layout.to_frame(self.target)
        if not layout.in_image((tx, ty)):
            return
        dark = canvas.c(style.DARK_TEXT)
        ink = canvas.c(
            (255, 50, 120)
        )  # bright magenta-red: high contrast on white fridge & blue brim
        c = (int(round(tx)), int(round(ty)))
        if self.start is not None:
            sx, sy = layout.to_frame(self.start)
            if layout.in_image((sx, sy)):
                s = (int(round(sx)), int(round(sy)))
                cv2.arrowedLine(
                    canvas.img, s, c, dark, max(3, canvas.px(5)), cv2.LINE_AA, tipLength=0.14
                )
                cv2.arrowedLine(
                    canvas.img, s, c, ink, max(2, canvas.px(2.5)), cv2.LINE_AA, tipLength=0.14
                )
        r = max(10, canvas.px(16))
        arm = max(16, canvas.px(26))
        t_out = max(3, canvas.px(5))
        t_in = max(2, canvas.px(2.5))
        for p0, p1 in (
            ((c[0] - arm, c[1]), (c[0] + arm, c[1])),
            ((c[0], c[1] - arm), (c[0], c[1] + arm)),
        ):
            cv2.line(canvas.img, p0, p1, dark, t_out, cv2.LINE_AA)
        cv2.circle(canvas.img, c, r, dark, t_out, cv2.LINE_AA)
        for p0, p1 in (
            ((c[0] - arm, c[1]), (c[0] + arm, c[1])),
            ((c[0], c[1] - arm), (c[0], c[1] + arm)),
        ):
            cv2.line(canvas.img, p0, p1, ink, t_in, cv2.LINE_AA)
        cv2.circle(canvas.img, c, r, ink, t_in, cv2.LINE_AA)
        cv2.circle(canvas.img, c, max(3, canvas.px(4)), ink, -1, cv2.LINE_AA)
        if self.label:
            ax0, ay0, ax1, ay1 = layout.area
            fs = canvas.px(14)
            tw, th = canvas.text_size(self.label, fs)
            pad_x, pad_y = canvas.px(7), canvas.px(4)
            rx0 = max(ax0 + 4, min(ax1 - tw - 2 * pad_x - 4, c[0] + r + canvas.px(8)))
            ry0 = max(ay0 + 4, min(ay1 - th - 2 * pad_y - 4, c[1] - (th + 2 * pad_y) // 2))
            canvas.round_rect(
                rx0,
                ry0,
                rx0 + tw + 2 * pad_x,
                ry0 + th + 2 * pad_y,
                canvas.px(6),
                style.ROLE_SURFACE,
            )
            canvas.text(self.label, rx0 + pad_x, ry0 + pad_y, fs, (255, 80, 145))


def grasp_target_layer(
    p_grasp_S, p_level_S, T_cam_S, K, label: str = "GRASP", min_z: float = 0.02
) -> GraspTargetLayer | None:
    """Project a 3D grasp point (and optional level start) in arm_mount onto this camera frame."""
    T = np.asarray(T_cam_S, dtype=float)
    K = np.asarray(K, dtype=float)

    def _proj(p_S):
        if p_S is None:
            return None
        pc = T[:3, :3] @ np.asarray(p_S, dtype=float) + T[:3, 3]
        if float(pc[2]) < min_z:
            return None
        return (
            float(K[0, 0] * pc[0] / pc[2] + K[0, 2]),
            float(K[1, 1] * pc[1] / pc[2] + K[1, 2]),
        )

    tgt = _proj(p_grasp_S)
    if tgt is None:
        return None
    return GraspTargetLayer(target=tgt, start=_proj(p_level_S), label=str(label))


@dataclass(frozen=True)
class Hud:
    """One moment of the grab's progress, as GrabTracker.hud says it."""

    step: int  # 0 Reach, 1 Grasp, 2 Carry
    spin_s: float  # the current step's elapsed time (the spinners turn with it)
    eta_s: float | None  # the step's time left (None: not shown)
    exact: bool  # eta_s from a planned trajectory alone
    banner: str = ""
    paused: bool = False  # the grab holds (refused at the pre-look): no ETA
    label: str = ""  # what the robot is doing now, in place of the step's name (doing, preview)
    sweep: bool = False  # the camera is being read: the scan line over the image
    path: tuple | None = None  # (pts_S, state, age_s) of the candidate path shown
    ghost: tuple | None = None  # (pts_S, age_s) of the candidate just refused, fading
    chips: tuple | None = None  # (n, k, rejected, accepted) of the search's candidates
    clear: bool = False  # "Path clear": a candidate was just taken
    mask: SegMaskLayer | None = None  # latest YOLO/YOLOE/SAM3 segmentation mask on the live feed
    risk: tuple | None = None  # (T_tool_S, risk_boxes, label) for red gripper collision overlay
    target: tuple | None = None  # (p_grasp_S, p_level_S, label) 3D grasp crosshair on live feed

    @property
    def eta_text(self) -> str:
        """ "Reach · 4 s left", "Grasp · ~9 s left", "Grasp · a moment", or the step alone; with a
        label: "Finding blue handle… · ~21 s", or the label alone."""
        name = STEPS[self.step]
        if self.label:
            if self.eta_s is None or self.eta_s <= 0.0:
                return self.label
            s = max(1, int(math.ceil(self.eta_s - 1e-6)))
            return f"{self.label} · {'' if self.exact else '~'}{s} s"
        if self.eta_s is None:
            return name
        if self.eta_s <= 0.0:
            return f"{name} · a moment"
        s = max(1, int(math.ceil(self.eta_s - 1e-6)))
        return f"{name} · {'' if self.exact else '~'}{s} s left"

    def layers(self, eta: bool = True) -> tuple:
        """The Checklist, the pill (the ETA, unless `eta` is False: a guide's count stands in; a
        label shows even then, the guide has no words for it: at the image's top, the guide's
        cue holds its foot), the chips under or over it, the banner (or "Path clear")."""
        out = [Checklist(STEPS, self.step, self.spin_s)]
        if self.mask is not None:
            out.insert(0, self.mask)
        at = BOTTOM if eta else TOP
        if self.label and not self.paused:
            out.append(WaitPill(self.eta_text if eta else self.label, self.spin_s,
                                show_after_s=math.inf, at=at))  # fmt: skip
        elif eta and not self.paused:
            out.append(WaitPill(self.eta_text, self.spin_s, show_after_s=math.inf))
        if self.chips is not None and not self.paused:
            out.append(Chips(*self.chips, top=not eta))
        if self.banner:
            out.append(StatusPill(self.banner))
        elif self.clear:
            out.append(StatusPill(PATH_CLEAR))
        return tuple(out)


@dataclass(frozen=True)
class _Preview:
    pts: np.ndarray | None  # N x 3, arm_mount (None: a search behind the camera: chips only)
    state: str
    t: float
    what: str
    k: int
    n: int
    label: str


class GrabTracker:
    """See the module's docstring. `clock`: seconds, monotonic (injected in tests). `typical_s`:
    every grab's step lengths (tests); else per route (TYPICAL_BY_ROUTE, begin's route)."""

    def __init__(self, typical_s: dict | None = None, clock=time.monotonic):
        self._fixed = None if typical_s is None else dict(typical_s)
        self.typical = dict(TYPICAL_S if typical_s is None else typical_s)
        self._clock = clock
        self._lock = threading.Lock()
        self.end()

    # ------------------------------------------------------------ the engine's side

    def end(self) -> None:
        """No grab: nothing drawn."""
        with self._lock:
            self._step = None
            self.item = None
            self._since = 0.0
            self._move = None  # (start, seconds) of the last trajectory sent in this step
            self._banner = None  # (text, until)
            self._paused = False
            self._risk = None
            self._target = None
            self._quiet()

    def _quiet(self) -> None:
        """No sub-phase, no path, no chips (under the lock)."""
        self._doing = None  # (label, sweep)
        self._preview = None  # _Preview: the candidate shown
        self._ghost = None  # (pts, t, label) of the candidate refused last
        self._chips = None  # [what, n, k, rejected, accepted, t]
        self._mask = None  # (SegMaskLayer, until)

    @property
    def active(self) -> bool:
        return self._step is not None

    @property
    def current(self) -> str | None:
        """The running step (REACH, GRASP, CARRY), None when no grab runs."""
        step = self._step
        return None if step is None else STEP_IDS[step]

    def begin(self, item=None, route: str | None = None) -> None:
        """The Grab press: Reach starts (again, after a back out). `route`: the grab the item gets
        (shelf_grab.route_of): its typical step lengths."""
        if self._fixed is None:
            self.typical = dict(TYPICAL_BY_ROUTE.get(route, TYPICAL_S))
        self.step(REACH, item)

    def step(self, step: str, item=None) -> None:
        """`step` (REACH, GRASP, CARRY) runs from now; `item`: the target as the arm sees it now
        (moved by the chair's drive-in), kept when None. A step already running goes on (the
        grasp reports each of its phases; a Retry's grasp resumes it) and never goes back except
        to a new Reach (a new press)."""
        i = STEP_IDS.index(step)
        now = self._clock()
        with self._lock:
            if item is not None:
                self.item = item
            resumed, self._paused = self._paused, False
            if self._step is not None and (i == self._step or (0 < i < self._step)):
                if resumed:  # a Retry after the hold: the step's typical time from here
                    self._since, self._move = now, None
                return
            self._step, self._since, self._move = i, now, None
            self._banner = None  # the arm's next step: the banner has done its job
            self._risk = None
            self._quiet()

    def move(self, seconds: float, label: str = "") -> None:
        """A trajectory of `seconds` was sent now (move_guard's check, as it is sent): the
        sub-phase and the search's chips are over (the path's rail stays)."""
        if not seconds > 0.0 or not math.isfinite(seconds):
            return
        with self._lock:
            if self._step is not None:
                self._move = (self._clock(), float(seconds))
                self._banner = None
                self._doing = None
                self._chips = None
                self._risk = None

    def hold(self) -> None:
        """The grab holds (refused or failed at the pre-look, the user choosing): no ETA."""
        with self._lock:
            self._paused = True
            self._quiet()

    def banner(self, text: str = RESUMING, seconds: float = BANNER_S) -> None:
        """`text` at the image's top until the next step or trajectory, or `seconds`."""
        with self._lock:
            self._banner = (str(text), self._clock() + float(seconds))

    def doing(self, label: str = "", sweep: bool = False) -> None:
        """What the robot is doing while the arm is still ("Finding blue handle…"), in the pill in
        place of the step's name until the next trajectory, step or doing(); `sweep`: the camera
        is being read (the scan line). doing() clears it. Nothing when no grab runs."""
        with self._lock:
            if self._step is not None:
                self._doing = (str(label), bool(sweep)) if label else None

    def mask(self, mask_bool, label: str = "", clipped: bool = False, hold_s: float = 6.0) -> None:
        """Show the generated segmentation mask on the user's live feed for `hold_s` seconds."""
        if mask_bool is None:
            with self._lock:
                self._mask = None
            return
        contours = mask_to_contours(mask_bool)
        if not contours:
            return
        layer = SegMaskLayer(contours=contours, label=str(label), clipped=bool(clipped))
        until = self._clock() + max(float(hold_s), 0.5)
        with self._lock:
            self._mask = (layer, until)

    def set_risk(self, T_tool_S, risk_boxes=(), label: str = "") -> None:
        """Show (or clear when T_tool_S is None) a 3D gripper collision-risk composite overlay."""
        with self._lock:
            if T_tool_S is None:
                self._risk = None
            else:
                self._risk = (
                    np.asarray(T_tool_S, dtype=float).copy(),
                    tuple(risk_boxes or ()),
                    str(label),
                )

    def set_target(self, p_grasp_S, p_level_S=None, label: str = "GRASP") -> None:
        """Show (or clear when p_grasp_S is None) the 3D grasp target crosshair on the live feed."""
        with self._lock:
            if p_grasp_S is None:
                self._target = None
            else:
                self._target = (
                    np.asarray(p_grasp_S, dtype=float).reshape(3).copy(),
                    None
                    if p_level_S is None
                    else np.asarray(p_level_S, dtype=float).reshape(3).copy(),
                    str(label),
                )

    def preview(self, pts_S, state: str, what: str = "path", k: int = 0, n: int = 0,
                reason: str = "", item_id: str | None = None) -> None:  # fmt: skip
        """A candidate of a search the grab runs (the module's docstring): its tool points
        `pts_S` (N x 3, arm_mount; None: behind the camera, chips only), `state` (TRYING,
        REJECTED, ACCEPTED, RAIL), the `k`-th (0-based) of `n` candidates of `what` ("path",
        "arm shape", "carry"), `reason` a refusal's why. Ignored when no grab runs, or `item_id`
        is not the grab's item (the route cache planning another). A lock swap: cheap enough for
        every candidate."""
        if self._step is None or state not in PREVIEW_STATES:
            return
        if item_id is not None and self.item is not None:
            if str(item_id) != str(getattr(self.item, "item_id", item_id)):
                return
        pts = None
        if pts_S is not None:
            pts = np.asarray(pts_S, dtype=float).reshape(-1, 3)
            if len(pts) > PREVIEW_PTS:
                idx = np.unique(np.round(np.linspace(0, len(pts) - 1, PREVIEW_PTS)).astype(int))
                pts = pts[idx]
            pts = pts.copy()
        n, k = max(0, int(n)), max(0, int(k))
        of = f" {k + 1}/{n}" if n > 1 else ""
        label = ""
        if state == TRYING:
            label = f"Checking {what}{of}…"
        elif state == REJECTED:
            more = n > 1 and k + 1 < n
            label = short_reason(reason) + (f" · trying {k + 2}/{n}" if more else "")
        now = self._clock()
        with self._lock:
            if self._step is None:
                return
            if n > 1:
                c = self._chips
                if c is None or c[0] != what or c[1] != n:
                    c = [what, n, k, (), None, now]
                c[2], c[5] = k, now
                if state == REJECTED and k not in c[3]:
                    c[3] = c[3] + (k,)
                if state == ACCEPTED:
                    c[4] = k
                self._chips = c
            if state == REJECTED:
                if pts is not None:
                    self._ghost = (pts, now, label)
                else:
                    self._ghost = (None, now, label)
                cur = self._preview
                if cur is not None and cur.state == TRYING and cur.k == k and cur.what == what:
                    self._preview = None  # the refused one leaves as the ghost
                self._doing = None
                return
            if state == RAIL and pts is None:
                return
            self._preview = _Preview(pts, state, now, what, k, n, label)
            self._doing = (label, False) if label else None

    # ------------------------------------------------------------ the feed's side

    def eta(self, now: float | None = None) -> tuple:
        """(seconds left in the current step or None, exact): a running trajectory's own time
        left; else the step's typical length less its elapsed time (0: "a moment"). Reach's move
        out ends at the pre-look: its time left is the step's (0 once it has arrived). Carry shows
        none until its trajectory (the user is backing the chair out)."""
        now = self._clock() if now is None else now
        with self._lock:
            step, since, move, paused = self._step, self._since, self._move, self._paused
        if step is None or paused:
            return None, False
        if step == 0 and move is not None:  # the move out ends at the pre-look: Reach's end
            return max(0.0, move[0] + move[1] - now), True
        if move is not None and now < move[0] + move[1]:
            left = move[0] + move[1] - now
            rest = self.typical[STEP_IDS[step]] - (now - since)
            return (left, True) if left >= rest else (rest, False)
        if step == 2:
            return None, False
        return max(0.0, self.typical[STEP_IDS[step]] - (now - since)), False

    def hud(self, now: float | None = None) -> Hud | None:
        now = self._clock() if now is None else now
        with self._lock:
            step, since, banner, paused = self._step, self._since, self._banner, self._paused
            doing, pv, ghost, chips, mask_rec, risk, target = (
                self._doing,
                self._preview,
                self._ghost,
                self._chips,
                self._mask,
                self._risk,
                self._target,
            )
        if step is None:
            return None
        text = banner[0] if banner is not None and now < banner[1] else ""
        left, exact = self.eta(now)
        label, sweep = doing if doing is not None else ("", False)
        if ghost is not None and now - ghost[1] < REJECT_LABEL_S:
            label, sweep = ghost[2], False  # the refusal's reason, read before the next try
        path = None
        if pv is not None and pv.pts is not None:
            state = pv.state
            if state == ACCEPTED and now - pv.t > ACCEPT_S + RAIL_EASE_S:
                state = RAIL
            path = (pv.pts, state, max(0.0, now - pv.t))
        gpath = None
        if ghost is not None and ghost[0] is not None and now - ghost[1] < REJECT_S:
            gpath = (ghost[0], max(0.0, now - ghost[1]))
        clear = (pv is not None and pv.pts is not None and pv.state == ACCEPTED
                 and now - pv.t < ACCEPT_S)  # fmt: skip
        ch = None
        if chips is not None:
            done = chips[4] is not None
            if not done or now - chips[5] < ACCEPT_S:
                ch = (chips[1], chips[2], tuple(chips[3]), chips[4])
        seg_mask = mask_rec[0] if mask_rec is not None and now < mask_rec[1] else None
        return Hud(step, max(0.0, now - since), left, exact, text, paused, label, sweep, path,
                   gpath, ch, clear, seg_mask, risk, target)  # fmt: skip


def banner_only(text: str = RESUMING) -> tuple:
    """The banner's layer alone (a guide's "Resuming…" before any grab step: the drive-in)."""
    return (StatusPill(text),)
