"""The table line-up guide's model and picture, without ROS (run.py feeds it on the robot, tools/ from a bag).

Where the chair stands decides whether the grab or the place plans: the container (grab) or the place spot (place)
has to sit near where the arm reaches it best, with the table square in front. The person drives the chair with the
joystick while the scene camera's feed shows where to go; nothing here moves the arm or the chair.

- Measuring: odom3d's 3D objects (/perception/object_detections, boxes in the camera's optical frame at the message's
  stamp, moved into base_link by TF there): the table's box gives its front as ramms_ui_tools' Face (face_from_box,
  the side facing the chair), the item (the food container, or the place spot) is a point on its top.
- Fixed in odom (the microwave's guide on the chair, 12-09, #173): the table and the item are the median of LOCK_N
  looks, each moved into odom by the chair's wheel odometry at its frame's stamp; while the chair drives, odometry
  alone moves them (an outline moved by every look, the estimator's drift, made the chair hard to line up). Once the
  chair has stood still STILL_S, LOCK_N new looks fix them again (odometry drifts a few cm over a drive). Without
  odom, the last fresh look is the pose.
- The goal: the chair square to the table's front, the item at `sweet` in arm_mount (the arm's best reach for the
  task). ParkModel (ramms_ui_tools example 10, a chair that drives and turns, never sideways) turns the chair's offset
  from it into "^ 5 cm forward", "< turn a little left", with hysteresis.
- The picture (`overlay`): the scene camera's image with the table's front edge and the item's ring where they have
  to be (yellow, dashed) and where they are now (blue, green once lined up), and a card from above: the chair, the
  table's edge and the item, target and live.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, replace

import cv2
import numpy as np
from ramms_ui_tools import Overlay, style
from ramms_ui_tools.guides import CHAIR, OwnerChip, PressBand
from ramms_ui_tools.parking import (
    BACK,
    FORWARD,
    NO_POSE,
    PARKED,
    SETTLING,
    TURN_LEFT,
    TURN_RIGHT,
    Face,
    Footprint,
    Parking,
    ParkModel,
    Pose2D,
    Spot,
    StatusPill,
    Tolerance,
    face_from_box,
    turn_level,
)
from ramms_ui_tools.render import Z_LAYER

# The chair's outline in base_link: ramms_ui_tools' Gen1.5 stand-in (as the microwave's guide). Not measured
FOOTPRINT = Footprint()
LOCK_N = 3  # with odom: the table and the item are fixed in odom at the median of this many looks ...
# ... and taken again (LOCK_N looks) once the chair has stood this still this long (the microwave's guide, 12-09: wheel
# odometry 2-4 cm off along after a 0.5 m, 45 deg drive; the camera isn't)
STILL_S, STILL_M, STILL_DEG = 0.6, 0.005, 0.5
REMODEL_M, REMODEL_DEG = 0.015, 1.5  # the goal is re-taken when that median moves this far ...
HELD_M, HELD_DEG = (
    0.05,
    4.0,
)  # ... and once the chair is near (ramms_ui_tools example 10: "held once NEAR"), only past
#   these: a goal that moves while the person lines up resets ParkModel (Lined up flickering to Hold still)
CAMERA_FRESH_S = 1.5  # without odom: a look older than this is no pose
ITEM_ON_TABLE_M = 0.12  # an item counts as on the table when it is within this of the table's top, in z
TABLE_CLASS = "table"


@dataclass(frozen=True)
class Task:
    """One task's line-up: `sweet` the item's best place in arm_mount (x, y; m), its words and its button."""

    name: str  # "grab" / "place"
    title: str
    item: str  # what the ring is, in the words: "the container", "the spot"
    item_classes: tuple  # odom3d classes that are the item (grab); () = the item is given (place)
    sweet: tuple
    button: str
    anyway: str
    heading_deg: float = 0.0  # the chair turned this far from square to the table's edge (+ = left)
    radius_m: float = 0.087  # the ring's radius (the container's brim)


# Where each task reaches best, in arm_mount (gen_1_5). grab: the 2026-12-08 dry run's grab that succeeded (20:05:13
# UTC: the container 0.89 m ahead, 0.16 m right of the arm, the chair 10 deg off square; the try before it, the
# container at 0.63 m / 0.26 m right, aborted). place: the spot of the place that succeeded next (20:06:56, from
# the same parking: 0.76 m ahead, 0.13 m right), inside the place's reach (0.70-1.10 m out)
GRAB = Task(
    "grab",
    "Line up with the table",
    "the container",
    ("food container",),
    (0.886, -0.156),
    "Grab",
    "Grab anyway",
    -10.0,
)
PLACE = Task(
    "place",
    "Line up with the table",
    "the spot",
    (),
    (0.756, -0.129),
    "Place",
    "Place anyway",
    -10.0,
)
# Provisional and loose, as the microwave's guide found on the chair (12-09: a tight box made the chair hard to line
# up; its opens worked 8 cm to the side): the task's own checks still refuse a bad parking
TOLERANCE = Tolerance(along=0.06, across=0.08, yaw_deg=8.0)


# ---------------------------------------------------------------------------- geometry


def mat(xyz=(0.0, 0.0, 0.0), q=(0.0, 0.0, 0.0, 1.0)) -> np.ndarray:
    x, y, z, w = q
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = xyz
    return T


def apply(T, pts) -> np.ndarray:
    pts = np.asarray(pts, float).reshape(-1, 3)
    return pts @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]


def pose3(p: Pose2D) -> np.ndarray:
    """A Pose2D as a 4x4 (level)."""
    c, s = math.cos(p.yaw), math.sin(p.yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = (p.x, p.y)
    return T


def project(T_cam_X, K, pts) -> np.ndarray | None:
    """3D points (frame X) to pixels through camera pose T_cam_X (camera <- X, optical); None when any is behind."""
    p = apply(T_cam_X, pts)
    if np.any(p[:, 2] < 0.05):
        return None
    return (p[:, :2] / p[:, 2:3]) @ np.asarray(K)[:2, :2].T + np.asarray(K)[:2, 2]


@dataclass(frozen=True)
class Look:
    """One measurement in base_link: the table's front (Face), its top's height, and the item (x, y, z) or None."""

    face: Face
    top_z: float
    item: tuple | None


def look_from(objects, base_T_frame, task: Task, item=None, depth=None) -> Look | None:
    """A Look from odom3d's objects (dicts: cls, p, q, size, in the message's frame) and base_link <- that frame.
    The table is the one the item is on (grab), else the nearest whose top is a table's height; `item` (base_link,
    place: the spot) is used as given. None without a table."""
    T = np.asarray(base_T_frame, float)
    tables, items = [], []
    for o in objects:
        R = T[:3, :3] @ mat(q=o["q"])[:3, :3]
        c = apply(T, o["p"])[0]
        if o["cls"] == TABLE_CLASS and 0.3 < c[2] + 0.5 < 2.0:
            tables.append((c, np.asarray(o["size"], float), R))
        elif o["cls"] in task.item_classes:
            items.append(c)
    if not tables:
        return None

    def top(t):
        c, size, R = t
        return float(c[2] + 0.5 * abs(R[2] @ size))

    def on(t, p):  # p over the table's footprint, near its top
        c, size, R = t
        local = R.T @ (p - c)
        return (
            all(abs(local[k]) <= size[k] / 2 + 0.03 for k in range(3) if abs(R[2, k]) <= 0.5)
            and abs(p[2] - top(t)) < ITEM_ON_TABLE_M
        )

    chosen, it = None, None
    if item is not None:  # the given spot: the table it is on
        it = np.asarray(item, float)
        under = [t for t in tables if on(t, np.r_[it[:2], top(t)])]
        if under:
            chosen = min(under, key=lambda t: abs(top(t) - it[2]))
    elif items:
        pairs = [(t, p) for t in tables for p in items if on(t, p)]
        if pairs:
            chosen, it = min(pairs, key=lambda tp: float(np.hypot(*tp[1][:2])))
    if chosen is None:
        chosen = min(tables, key=lambda t: float(np.hypot(*t[0][:2])))
    c, size, R = chosen
    face = face_from_box(c, size, R, toward=(0.0, 0.0), label="table")
    if depth is not None:  # (depth_m, K, base_T_cam): the edge as the depth sees it, where it can
        near = it[:2] if it is not None else c[:2]
        edge = edge_from_depth(depth[0], depth[1], depth[2], top(chosen), near=near, box=chosen)
        if edge is not None:
            face = edge
    return Look(face, top(chosen), None if it is None else tuple(map(float, it)))


EDGE_TOL_M = 0.02  # depth points within this of the table's top height are the top
EDGE_BIN_M = 0.02  # the front edge: the nearest top point per this much sideways ...
EDGE_INLIER_M = 0.015  # ... and a line through them (RANSAC: within this)
EDGE_MIN_BINS = 12


EDGE_BOX_GROW_M = 0.15  # the edge's points: inside odom3d's table box grown this much (not the arm over the table)


def edge_from_depth(depth_m, K, base_T_cam, top_z, near=None, stride=2, rng=None, box=None) -> Face | None:
    """The table's front edge from the scene camera's depth (m), in base_link: the points at the top's height
    (`top_z`, odom3d's table), the nearest per EDGE_BIN_M sideways, a line through them (RANSAC). odom3d's box turns
    with what it sees of the top (on gen_1_5, 2026-12-08, 20 deg off a square counter, its axes swapping as the chair
    drove in); the edge is what the chair has to square up to. `near` (x, y): keep the edge within 0.6 m sideways of
    it (the item, or the box's centre). None when too little of the edge is seen."""
    d = np.asarray(depth_m, float)[::stride, ::stride]
    K = np.asarray(K, float)
    v, u = np.nonzero((d > 0.2) & (d < 2.5))
    if len(v) < 100:
        return None
    z = d[v, u]
    uu, vv = u * stride, v * stride
    P = np.c_[(uu - K[0, 2]) * z / K[0, 0], (vv - K[1, 2]) * z / K[1, 1], z]
    P = apply(base_T_cam, P)
    P = P[(np.abs(P[:, 2] - top_z) < EDGE_TOL_M) & (P[:, 0] > 0.2)]
    if box is not None:  # (centre, size, R): the table's box, in base_link; its horizontal sides grown
        c, size, R = box
        local = (P - np.asarray(c)) @ np.asarray(R)
        keep = np.ones(len(P), bool)
        for k in range(3):
            if abs(R[2, k]) <= 0.5:
                keep &= np.abs(local[:, k]) <= size[k] / 2 + EDGE_BOX_GROW_M
        P = P[keep]
    if near is not None:
        P = P[np.abs(P[:, 1] - near[1]) < 0.6]
    if len(P) < 50:
        return None
    bins = np.floor(P[:, 1] / EDGE_BIN_M).astype(int)
    pts = []
    for b in np.unique(bins):
        xs = P[bins == b, 0]
        if len(xs) >= 3:  # the second nearest: the edge itself, past one stray point
            pts.append((float(np.partition(xs, 1)[1]), (b + 0.5) * EDGE_BIN_M))
    if len(pts) < EDGE_MIN_BINS:
        return None
    pts = np.asarray(pts)
    rng = np.random.default_rng(0) if rng is None else rng
    best = None
    for _ in range(80):  # x = a + b y
        i, j = rng.choice(len(pts), 2, replace=False)
        if abs(pts[i, 1] - pts[j, 1]) < 0.05:
            continue
        b = (pts[j, 0] - pts[i, 0]) / (pts[j, 1] - pts[i, 1])
        a = pts[i, 0] - b * pts[i, 1]
        inl = np.abs(pts[:, 0] - (a + b * pts[:, 1])) / math.hypot(1.0, b) < EDGE_INLIER_M
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < EDGE_MIN_BINS:
        return None
    q = pts[best]
    b, a = np.polyfit(q[:, 1], q[:, 0], 1)  # least squares on the inliers
    y0, y1 = float(q[:, 1].min()), float(q[:, 1].max())
    ym = (y0 + y1) / 2.0
    yaw = math.atan2(b, -1.0)  # the edge's outward normal: toward the chair (-x), turned as the edge is
    return Face(float(a + b * ym), ym, yaw, (y1 - y0) * math.hypot(1.0, b), 0.6, "table")


def spot_for(face: Face, goal: Pose2D, tolerance: Tolerance, footprint: Footprint = FOOTPRINT) -> Spot:
    """The Spot whose goal by `face` is `goal` (base_link in the face's frame W) (the microwave guide's)."""
    rel = face.frame.inverse() * goal
    c, s = math.cos(rel.yaw), math.sin(rel.yaw)
    fx, fy = footprint.front, footprint.centre[1]
    return Spot(
        standoff=rel.x + (c * fx - s * fy),
        left=-(rel.y + (s * fx + c * fy)),
        heading_deg=math.degrees(rel.yaw - math.pi),
        tolerance=tolerance,
    )


def goal_for(face_W: Face, item_W, sweet_base, heading_deg=0.0) -> Pose2D:
    """base_link in W with the chair facing `face_W`, turned `heading_deg` from square (+ = left), and the item at
    `sweet_base` (x, y in base_link). Without an item: a point 0.25 m in from the face's centre."""
    yaw = face_W.yaw + math.pi + math.radians(heading_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    if item_W is None:  # the table's centre straight ahead of the sweet spot, the edge at the sweet spot's distance
        item_W = (face_W.x + math.cos(face_W.yaw) * -0.25, face_W.y + math.sin(face_W.yaw) * -0.25)
    sx, sy = sweet_base
    yaw = math.atan2(math.sin(yaw), math.cos(yaw))
    return Pose2D(float(item_W[0] - (c * sx - s * sy)), float(item_W[1] - (s * sx + c * sy)), yaw)


# ---------------------------------------------------------------------------- the words


def _amount(step) -> str:
    if step.kind in (FORWARD, BACK):
        cm = max(1, round(step.amount * 100))
        return f"{cm} cm" if cm < 100 else f"{step.amount:.1f} m"
    return ("a little", "", "a quarter turn", "round")[turn_level(math.degrees(step.amount))]


def hint(step) -> str:
    """One move as the band says it, the arrow first: "^ 5 cm forward", "< turn a little left"."""
    if step.kind == FORWARD:
        return f"^ {_amount(step)} forward"
    if step.kind == BACK:
        return f"v {_amount(step)} back"
    side, arrow = ("left", "<") if step.kind == TURN_LEFT else ("right", ">")
    how = _amount(step)
    return (
        f"{arrow} turn {side}" if not how else f"{arrow} turn {how} {side}".replace("turn round " + side, "turn round")
    )


def sentence(parking, task: Task) -> tuple[str, tuple]:
    """The panel's sentence and its key (re-send when the key changes)."""
    if parking.state == NO_POSE:
        return "Looking for the table. Keep the chair still for a moment.", (NO_POSE,)
    if parking.state == PARKED:
        return f"Lined up with the table. Press {task.button}.", (PARKED,)
    if parking.state == SETTLING:
        return "Nearly lined up. Hold still.", (SETTLING,)
    first = parking.steps[0] if parking.steps else None
    move = {
        FORWARD: "drive forward",
        BACK: "back up",
        TURN_LEFT: "turn left",
        TURN_RIGHT: "turn right",
    }.get(getattr(first, "kind", None), "line up")
    return (
        f"Line the chair up with the table: {move}, following the arrows under the camera."
        + (f" Or press {task.anyway}." if task.anyway else ""),
        ("move", move),
    )


# ---------------------------------------------------------------------------- layers (pure, picklable)


def _dashed(img, pts, colour, thick, dash, closed=False):
    pts = [np.asarray(p, float) for p in pts]
    segs = list(zip(pts, pts[1:] + pts[:1] if closed else pts[1:], strict=False))
    for a, b in segs:
        d = float(np.linalg.norm(b - a))
        n = max(1, int(d // dash))
        for i in range(0, n, 2):
            p0, p1 = a + (b - a) * (i / n), a + (b - a) * (min(i + 1, n) / n)
            cv2.line(
                img,
                tuple(np.round(p0).astype(int)),
                tuple(np.round(p1).astype(int)),
                colour,
                thick,
                cv2.LINE_AA,
            )


@dataclass(frozen=True)
class Outline:
    """Polylines in source pixels on the camera image, in a colour token, solid or dashed, with a dark halo."""

    lines: tuple
    rgb: tuple
    dashed: bool = False
    width: int = 6
    closed: tuple = ()  # per line: drawn closed (a ring)
    z: float = Z_LAYER

    def draw(self, canvas, layout) -> None:
        w, halo = canvas.px(self.width), canvas.c(style.LETTERBOX)
        x0, y0, x1, y1 = layout.area
        roi = canvas.img[y0:y1, x0:x1]
        for k, line in enumerate(self.lines):
            closed = bool(self.closed[k]) if k < len(self.closed) else False
            pts = [np.asarray(layout.to_frame(p)) - (x0, y0) for p in line]
            for colour, thick in ((halo, w + canvas.px(4)), (canvas.c(self.rgb), w)):
                if self.dashed:
                    _dashed(roi, pts, colour, thick, canvas.px(22), closed)
                else:
                    cv2.polylines(roi, [np.round(pts).astype(np.int32)], closed, colour, thick, cv2.LINE_AA)


@dataclass(frozen=True)
class Area:
    """A filled polygon in source pixels on the camera image: a colour token, see-through, with a solid edge."""

    pts: tuple
    rgb: tuple
    alpha: float = 0.3
    width: int = 4
    z: float = Z_LAYER

    def draw(self, canvas, layout) -> None:
        x0, y0, x1, y1 = layout.area
        roi = canvas.img[y0:y1, x0:x1]
        poly = np.round([np.asarray(layout.to_frame(p)) - (x0, y0) for p in self.pts]).astype(np.int32)
        over = roi.copy()
        cv2.fillPoly(over, [poly], canvas.c(self.rgb), cv2.LINE_AA)
        roi[:] = cv2.addWeighted(over, self.alpha, roi, 1.0 - self.alpha, 0.0)
        cv2.polylines(roi, [poly], True, canvas.c(self.rgb), canvas.px(self.width), cv2.LINE_AA)


def clip_beyond(poly, a, b, away_from=(0.0, 0.0)):
    """`poly` (x, y[, z] rows) cut by the line through a and b (x, y), the side `away_from` is not on kept
    (Sutherland-Hodgman): the zone on the table's side of its front edge, the chair at base_link's origin."""
    pts = np.asarray(poly, float)
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])

    def side(p):
        return (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)

    s0 = side(away_from)
    if abs(s0) < 1e-9:
        return pts
    keep = [side(p) * s0 < 0 for p in pts]
    out = []
    for i in range(len(pts)):
        p, q = pts[i], pts[(i + 1) % len(pts)]
        kp, kq = keep[i], keep[(i + 1) % len(pts)]
        if kp:
            out.append(p)
        if kp != kq:
            sp, sq = side(p), side(q)
            out.append(p + (q - p) * (sp / (sp - sq)))
    return np.asarray(out, float)


@dataclass(frozen=True)
class TopCard:
    """A card (bottom right) from above, chair-fixed, its forward up: the table's edge and the item where they have
    to be (yellow, dashed) and where they are (blue; green once lined up), the chair as a chevron and the arm's base
    as a dot. Points are (x forward, y left) m in base_link."""

    target_edge: tuple
    target_item: tuple | None
    live_edge: tuple | None
    live_item: tuple | None
    arm: tuple
    radius_m: float
    ok: bool = False
    mid: tuple = (0.55, 0.0)  # base_link (x, y) at the card's centre
    span_m: float = 1.6  # m across the card
    z: float = Z_LAYER + 1

    def draw(self, canvas, layout) -> None:
        S, m = canvas.px(250), canvas.px(14)
        ax0, ay0, ax1, ay1 = layout.area
        cx0, cy0 = ax1 - m - S, ay1 - m - S
        canvas.round_rect(cx0, cy0, cx0 + S, cy0 + S, canvas.px(18), style.PANEL_NAVY)
        scale = S / self.span_m
        mid = np.asarray(self.mid, float)

        def px(p):
            d = np.asarray(p, float)[:2] - mid
            return (S / 2 - d[1] * scale, S / 2 - d[0] * scale)

        img = canvas.img[int(cy0) : int(cy0) + S, int(cx0) : int(cx0) + S]

        def line(ends, rgb, dashed, thick):
            a, b = (np.asarray(px(e)) for e in ends)
            if dashed:
                _dashed(img, [a, b], canvas.c(rgb), thick, canvas.px(12))
            else:
                cv2.line(
                    img,
                    tuple(np.round(a).astype(int)),
                    tuple(np.round(b).astype(int)),
                    canvas.c(rgb),
                    thick,
                    cv2.LINE_AA,
                )

        def ring(p, rgb, dashed):
            c, r = np.asarray(px(p)), max(3, int(self.radius_m * scale))
            if dashed:
                pts = [
                    c + r * np.array([math.cos(a), math.sin(a)])
                    for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)
                ]
                _dashed(img, pts, canvas.c(rgb), canvas.px(4), canvas.px(6), closed=True)
            else:
                cv2.circle(img, tuple(np.round(c).astype(int)), r, canvas.c(rgb), canvas.px(4), cv2.LINE_AA)

        live = style.SUCCESS if self.ok else style.ITEM_BLUE
        line(self.target_edge, style.ACCENT_YELLOW, not self.ok, canvas.px(6))
        if self.target_item is not None:
            ring(self.target_item, style.ACCENT_YELLOW, not self.ok)
        if self.live_edge is not None:
            line(self.live_edge, live, False, canvas.px(5))
        if self.live_item is not None:
            ring(self.live_item, live, False)
        # the chair: its front edge (the footrests) and a chevron; the arm's base as a dot
        fl, fr = (
            px((FOOTPRINT.front - 0.55, FOOTPRINT.left)),
            px((FOOTPRINT.front - 0.55, FOOTPRINT.right)),
        )
        cv2.line(
            img,
            tuple(map(int, fl)),
            tuple(map(int, fr)),
            canvas.c(style.TEXT_SECONDARY),
            canvas.px(3),
            cv2.LINE_AA,
        )
        bx, by = px((0.05, 0.0))
        chev = np.array(
            [
                [bx - canvas.px(14), by + canvas.px(8)],
                [bx, by - canvas.px(8)],
                [bx + canvas.px(14), by + canvas.px(8)],
            ]
        )
        cv2.polylines(
            img,
            [np.round(chev).astype(np.int32)],
            False,
            canvas.c(style.WHITE),
            canvas.px(4),
            cv2.LINE_AA,
        )
        cv2.circle(img, tuple(map(int, px(self.arm))), canvas.px(6), canvas.c(style.WHITE), -1, cv2.LINE_AA)
        canvas.text(
            "From above",
            cx0 + canvas.px(14),
            cy0 + S - canvas.px(40),
            canvas.px(style.TEXT_MIN),
            style.TEXT_SECONDARY,
        )


# ---------------------------------------------------------------------------- the frame


@dataclass(frozen=True)
class View:
    """Everything one frame needs (source pixels, base_link): built by Guide.view, drawn by overlay()."""

    parking: object
    target_px: tuple
    live_px: tuple | None
    card: TopCard | None
    crop: tuple | None
    lined: bool | None = None  # a zone's (Guide.zone_base): the item inside it; None: the parking's own


def overlay(view: View, task: Task, panel_side: str = "right") -> Overlay:
    """The frame for `view`: the ghost on the image, the card, the words."""
    p = view.parking
    lined = p.state == PARKED if view.lined is None else view.lined
    layers = [OwnerChip(CHAIR, "", title=task.title)]
    if view.target_px and view.lined is not None:
        layers += [Area(line, style.SUCCESS) for line, _closed in view.target_px]  # a zone: the area to be in
    elif view.target_px:
        lines, closed = zip(*view.target_px, strict=True)
        layers.append(Outline(lines, style.ACCENT_YELLOW, dashed=not lined, closed=closed))
    if view.live_px:
        lines, closed = zip(*view.live_px, strict=True)
        layers.append(Outline(lines, style.SUCCESS if lined else style.ITEM_BLUE, width=4, closed=closed))
    if view.card is not None:
        layers.append(replace(view.card, ok=lined))
    hints, message = (), ""
    if p.state == NO_POSE:
        message = "Looking for the table"
    elif lined:
        layers += [StatusPill("Lined up" if view.lined is None else "In reach"), PressBand(task.button, panel_side)]
    elif view.lined is not None:
        hints = ("Drive until it is inside the green area",)
    elif p.state == SETTLING:
        hints = ("Hold still",)
    else:
        hints = tuple(hint(s) for s in p.steps[:2]) or ("Hold still",)
    return Overlay(title="", hints=hints, message=message, crop=view.crop, layers=tuple(layers))


# ---------------------------------------------------------------------------- the model


def _median_pose(poses):
    yaw0 = poses[-1][2]
    yaws = [yaw0 + math.atan2(math.sin(y - yaw0), math.cos(y - yaw0)) for _, _, y in poses]
    return (
        statistics.median(p[0] for p in poses),
        statistics.median(p[1] for p in poses),
        statistics.median(yaws),
    )


class Guide:
    """The guide's state for one task: the looks in odom, ParkModel, and the View for any instant. `odom()`: base_link
    in odom now (Pose2D), or None when TF has none. T_base_arm, T_base_cam: base_link <- arm_mount, <- the camera's
    optical frame (the scene camera rides on the chair, so these are fixed)."""

    def __init__(
        self,
        task: Task,
        T_base_arm,
        T_base_cam,
        K,
        src_size,
        odom,
        tolerance=TOLERANCE,
        clock=time.monotonic,
    ):
        self.task, self.tolerance, self.odom, self.clock = task, tolerance, odom, clock
        self.T_base_arm, self.T_base_cam, self.K = (
            np.asarray(T_base_arm, float),
            np.asarray(T_base_cam, float),
            K,
        )
        self.src_size = src_size
        sb = apply(self.T_base_arm, [task.sweet[0], task.sweet[1], 0.0])[0]
        self.sweet_base = (float(sb[0]), float(sb[1]))
        self.faces, self.items, self.top_z = (
            [],
            [],
            None,
        )  # looks toward the next fix, in W (odom): (x, y, yaw) / (x, y)
        self.fixed = None  # (face (x, y, yaw), item (x, y) or None): the fix in W, moved by odometry alone
        # a zone in place of the target (box opening: where the arm can open the box from): its corners in
        # base_link at the table's top (chair-fixed), drawn in the target's place, and whether the item is in it
        self.zone_base, self.reach_ok = None, None
        self.wants_looks = True
        self._still = None  # (pose, since, looked again): the chair's pose since it last moved
        self.last = None  # (Look, monotonic time)
        self.use_odom = None
        self.model = self.model_face = None
        self.state = None  # the last view's ParkModel state
        self.parking = None  # the last update's Parking

    # -- measurements
    def measured(self, look: Look | None, P: Pose2D | None) -> None:
        """A look (base_link, None: no table) and the chair's odom pose when its frame was taken (None: no odom)."""
        if look is None:
            return
        self.last = (look, self.clock())
        if self.use_odom is None:
            self.use_odom = P is not None
        self.top_z = look.top_z
        if self.use_odom and P is not None and self.wants_looks:
            f = look.face.moved(P)
            self.faces.append((f.x, f.y, f.yaw))
            if look.item is not None:
                it = P.points([look.item[:2]])[0]
                self.items.append((float(it[0]), float(it[1])))
            if len(self.faces) >= LOCK_N:
                item = None
                if self.items:
                    item = (statistics.median(i[0] for i in self.items), statistics.median(i[1] for i in self.items))
                self.fixed, self.faces, self.items, self.wants_looks = (_median_pose(self.faces), item), [], [], False
                if self._still is not None:
                    self._still = (*self._still[:2], True)  # this still spell is measured

    def watch(self, P: Pose2D | None, now: float) -> None:
        """The chair's odom pose now: once it has stood still STILL_S since it last moved, look again."""
        if not self.use_odom or P is None:
            return
        s0 = self._still
        if s0 is None or (
            math.hypot(P.x - s0[0].x, P.y - s0[0].y) > STILL_M
            or abs(math.degrees(math.atan2(math.sin(P.yaw - s0[0].yaw), math.cos(P.yaw - s0[0].yaw)))) > STILL_DEG
        ):
            self._still = (P, now, False)
            return
        if not s0[2] and self.fixed is not None and now - s0[1] >= STILL_S:
            self.wants_looks, self.faces, self.items = True, [], []
            self._still = (*s0[:2], True)

    def _W(self):
        """(face, item) in W, or (None, None)."""
        if self.last is None:
            return None, None
        look = self.last[0]
        if not self.use_odom:  # W = base_link at the last look
            return look.face, None if look.item is None else look.item[:2]
        if self.fixed is None:
            return None, None
        (x, y, yaw), item = self.fixed
        return replace(look.face, x=x, y=y, yaw=yaw), item

    def pose(self) -> Pose2D | None:
        if self.use_odom:
            return self.odom()
        if self.last is None or self.clock() - self.last[1] > CAMERA_FRESH_S:
            return None
        return Pose2D(0.0, 0.0, 0.0)

    def _ensure_model(self):
        face_W, item_W = self._W()
        if face_W is None:
            return None
        key = (face_W.x, face_W.y, face_W.yaw, item_W)
        if self.model is not None:
            fx, fy, fyaw, it = self.model_face
            near = self.state not in (None, NO_POSE, "far")
            m, deg = (HELD_M, HELD_DEG) if near else (REMODEL_M, REMODEL_DEG)
            # the edge's line, not its middle: the middle slides along the edge with what the camera sees of it
            across = abs((face_W.x - fx) * math.cos(fyaw) + (face_W.y - fy) * math.sin(fyaw))
            moved = (
                across > m
                or abs(math.degrees(math.atan2(math.sin(face_W.yaw - fyaw), math.cos(face_W.yaw - fyaw)))) > deg
            )
            if (item_W is None) != (it is None) or (
                item_W is not None and math.hypot(item_W[0] - it[0], item_W[1] - it[1]) > m
            ):
                moved = True
            if not moved:
                return self.model
        goal = goal_for(face_W, item_W, self.sweet_base, self.task.heading_deg)
        spot = spot_for(face_W, goal, self.tolerance)
        self.model = ParkModel(
            spot,
            face_W,
            FOOTPRINT,
            task=self.task.name,
            settle_s=0.6,
            aim_deg=12.0,
            lead_min=0.15,
            lead_max=0.4,
            approach_m=0.3,
        )
        self.model_face, self.goal_W, self.face_W, self.item_W = key, goal, face_W, item_W
        return self.model

    # -- the picture
    def _edge_and_ring(self, face_base: Face, item_base, z):
        """The table's front edge (a 3D line at the top's height) and the item's ring, in base_link."""
        e = face_base.edge() if hasattr(face_base, "edge") else None
        if e is None:
            return None, None
        edge = np.c_[np.asarray(e, float)[:, :2], [z, z]]
        ring = None
        if item_base is not None:
            a = np.linspace(0, 2 * math.pi, 32, endpoint=False)
            ring = np.c_[
                item_base[0] + self.task.radius_m * np.cos(a),
                item_base[1] + self.task.radius_m * np.sin(a),
                np.full(32, z),
            ]
        return edge, ring

    def _px(self, edge, ring):
        T_cam_base = np.linalg.inv(self.T_base_cam)
        out = []
        for pts, closed in ((edge, False), (ring, True)):
            if pts is None:
                continue
            uv = project(T_cam_base, self.K, pts)
            if uv is not None:
                out.append((tuple(map(tuple, uv)), closed))
        return tuple(out)

    def view(self, at: Pose2D | None = None) -> View:
        """The View now. `at`: draw the live outline for the chair at this odom pose (the shown camera frame's, so it
        moves with the image, not ahead of it), keeping the words as the last update left them."""
        model = self._ensure_model()
        if at is not None and model is not None and self.parking is not None:
            pose, parking = at, self.parking
        else:
            pose = self.pose() if model is not None else None
            parking = Parking(NO_POSE, footprint=FOOTPRINT) if model is None else model.update(pose, self.clock())
            self.parking = parking
        self.state = parking.state
        if model is None:
            return View(parking, (), None, None, None)
        z = self.top_z
        # the target: the table and the item as they are when the chair stands at the goal (chair-fixed)
        to_goal = self.goal_W.inverse()
        face_t = self.face_W.moved(to_goal)
        item_t = None if self.item_W is None else tuple(to_goal.points([self.item_W])[0])
        if self.item_W is None:
            item_t = self.sweet_base  # the place: the spot is where the arm reaches best
        edge_t, ring_t = self._edge_and_ring(face_t, item_t, z)
        target_px = self._px(edge_t, ring_t)
        zone = self.zone_base is not None
        if zone:
            target_px = ()  # the zone alone, no exact spot: drawn below, cut at the table's front edge as it is now
        live_px = card_live = card_item = None
        if pose is not None:
            inv = pose.inverse()
            face_n = self.face_W.moved(inv)
            item_n = None if self.item_W is None else tuple(inv.points([self.item_W])[0])
            edge_n, ring_n = self._edge_and_ring(face_n, item_n, z)
            live_px = self._px(edge_n, ring_n) or None
            card_live, card_item = tuple(map(tuple, edge_n[:, :2])), item_n
            if zone:
                on_table = clip_beyond(self.zone_base, edge_n[0], edge_n[1])
                if len(on_table) >= 3:
                    target_px = self._px(None, on_table)
        far = max(float(edge_t[:, 0].max()), 0.9)  # the card frames the chair (x ~ 0) to just past the table's edge
        card = TopCard(
            card_live if zone and card_live is not None else tuple(map(tuple, edge_t[:, :2])),
            None if zone else item_t,
            card_live,
            card_item,
            tuple(self.T_base_arm[:2, 3]),
            self.task.radius_m,
            mid=(far / 2.0 + 0.1, 0.0),
            span_m=far + 0.6,
        )
        return View(parking, target_px, live_px, card, None, lined=self.reach_ok if zone else None)
