"""Lining the chair up with the fridge before the open, on the chair's UI (node param `ui_line_up`, on by default).

The microwave's line-up guide (rammp-kitchen-capability-engines #173, microwave/line_up.py) for the fridge: the same
model, words and frames, with the fridge's own handle detector as the measurement and its own reference.

Where the chair stands decides whether the open plans and runs clear: on gen_1_5 the opens that opened the door
(2026-12-08 19:49, 2026-12-09 20:08 UTC) had the handle 0.82-0.88 m ahead and 0.16-0.17 m right of the arm, the door
within 2 deg of square; the ones that didn't stood 0.12 m further left (the hook pull didn't plan), or turned 5.5 deg
(an unexpected contact), or reached 0.97-0.98 m. The arm waits at the open's start pose; the wrist camera's feed fills
the UI's camera overlay with a guide, and the person drives the chair with the joystick until it says lined up, then
presses Open the door (or Open anyway at any time).

- Measuring: the open's own look, once: SAM 3's handle instances on the newest wrist frame, the fridge detector's
  handle and door fit (the shared door perception) a second or so per look. One measurement is the fridge's front
  (`Front`): the handle, the door's outward normal (toward the chair), its hinge (none: the hinge is placed later) and
  height, in arm_mount.
- Pinned in odom, the words (ParkModel) and the picture (ghost, top, gauges, arrow; `STYLES`): as the microwave's.
- Lined up (node param `line_up_region`, on by default): wherever the hook plan library hooked the handle round the
  reference (line_up_region.py: ParkModel's placement region), the words still steering to the reference. Off: within
  the tolerance of the reference (`line_up_along_m` 5 cm, `line_up_across_m` 8 cm, `line_up_yaw_deg` 6 deg).

The arm holds still at the start pose all along; nothing here moves it or the chair.
"""

from __future__ import annotations

import math
import statistics
import threading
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
    ParkModel,
    Pose2D,
    Spot,
    StatusPill,
    Tolerance,
    turn_level,
)
from ramms_ui_tools.placement import RegionSpot
from ramms_ui_tools.render import Z_LAYER

from . import line_up_region

# floor_box: the scene camera, a box on the floor and a map (floor_box.py, #173's view); the rest on the wrist camera
STYLES = ("ghost_top", "ghost", "top", "gauges", "arrow", "floor_box")
TITLE = "Line up with the fridge"
BUTTON_OPEN, BUTTON_ANYWAY = "Open the door", "Open anyway"
DOOR_PAST_HANDLE_M = 0.03  # the door's free edge this far past the handle
DOOR_WIDTH_M = 0.365  # handle to hinge along the door (the open's measured hinge offset, door frame)
DOOR_HALF_HEIGHT_M = 0.25  # the door drawn this far above and below the handle when the look gives no door height
HANDLE_HALF_M = 0.12  # the handle bar's half height, drawn (its visible 0.21-0.45 m on 12-09)
# Where the chair has to stand: the fridge's front as the open that last opened the door saw it (gen_1_5, 2026-12-09
# 20:08:03 UTC, the mean of its two looks: run 20261209_200800_open; the door opened to 93 deg). The hinge: the open's
# measured offset, DOOR_WIDTH_M along the door from the handle (the look itself sees none). The open of 2026-12-08
# 19:49 (handle 6.4 cm further out, the door square) opened it too
REF = {
    "handle": (0.8167, -0.1678, 0.3359),
    "normal": (-0.99958, 0.02899, 0.0),
    "hinge": (0.8167 + 0.02899 * DOOR_WIDTH_M, -0.1678 + 0.99958 * DOOR_WIDTH_M, 0.3359),
    "door_z": None,
}
# base_link <- arm_mount on gen_1_5 (TF, 2026-12-09); the node reads it from TF and falls back to this
T_BASE_ARM_GEN15 = (0.077, 0.344, 0.502)
# The chair's outline in base_link. ramms_ui_tools' stand-in for the Gen1.5 (base_link 0.49 m behind the drive axle):
# its centre is where ParkModel measures the errors and where the chair turns on the spot. Not measured on gen_1_5
FOOTPRINT = Footprint()
LOCK_N = 3  # with odom: the face is fixed in odom at the median of this many looks, then moved by odom alone
# ... and taken again (LOCK_N looks) once the chair has stood this still this long: odometry drifts over a drive (the
# microwave's guide, 12-09: 2-4 cm along after a 0.5 m, 45 deg drive), the camera doesn't
STILL_S, STILL_M, STILL_DEG = 0.6, 0.005, 0.5
# Smoother (the first chair run, 12-10 00:48): a fix needs only 2 looks that agree (looks took 1.3-1.9 s and half
# missed the handle at first: 3 hits made "Looking" last ~8 s) ...
AGREE_M, AGREE_DEG = 0.02, 3.0
# ... a re-fix within this of the last fix moves nothing (no jump for nothing) ...
REFIX_M, REFIX_DEG = 0.015, 1.5
# ... and one that moves the face glides the outline there over GLIDE_S instead of snapping (that run's re-fix moved
# it 6 cm / 5 deg at once)
GLIDE_S = 0.5
REMODEL_M, REMODEL_DEG = 0.015, 1.5  # the guide's goal is re-taken when the face moves this far ...
# ... and once near, only past these: a goal re-taken resets "Lined up" to "Hold still" (that run flickered)
HELD_M, HELD_DEG = 0.03, 3.0
CAMERA_FRESH_S = 1.5  # without odom: a measurement older than this is no pose
FEED_HZ = 15.0
LOOP_S = 0.05  # the UI poll between measurements
PANEL_MIN_S = 1.5  # the panel's text re-sent at most this often
BEAT_S = 20.0  # ctx.progress while the person lines up: the line-up can outlast the orchestrator's 120 s


# ---------------------------------------------------------------------------- geometry


def _T(x=0.0, y=0.0, z=0.0, yaw=0.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:3, 3] = (x, y, z)
    return T


def planar(pose: Pose2D) -> np.ndarray:
    """A Pose2D as a 4x4 (z and tilt unchanged)."""
    return _T(pose.x, pose.y, 0.0, pose.yaw)


def _apply(T, pts) -> np.ndarray:
    pts = np.asarray(pts, float).reshape(-1, 3)
    return pts @ T[:3, :3].T + T[:3, 3]


@dataclass(frozen=True)
class Front:
    """The fridge's front as one detection gives it, in one frame (arm_mount): the handle (3), the door's outward
    normal (3, level: toward the chair), the hinge (3, or None) and the door's bottom and top z."""

    handle: tuple
    normal: tuple
    hinge: tuple | None
    z: tuple

    @staticmethod
    def from_det(det) -> Front | None:
        """From a detection dict (HandleDetector.detect, a look's *_result.json); None without a handle or normal."""
        if det is None or det.get("handle") is None or det.get("normal") is None:
            return None
        n = np.asarray(det["normal"], float)[:2]
        if float(np.hypot(*n)) < 1e-6:
            return None
        h = np.asarray(det["handle"], float)
        z = det.get("door_z")
        if z is None:
            z = (h[2] - DOOR_HALF_HEIGHT_M, h[2] + DOOR_HALF_HEIGHT_M)
        hinge = det.get("hinge")
        return Front(
            tuple(map(float, h)),
            (float(n[0] / np.hypot(*n)), float(n[1] / np.hypot(*n)), 0.0),
            None if hinge is None else tuple(map(float, hinge)),
            (float(z[0]), float(z[1])),
        )

    def moved(self, T) -> Front:
        """This front through the rigid 4x4 `T` (a level turn and a shift)."""
        n = T[:3, :3] @ np.asarray(self.normal)
        return Front(
            tuple(_apply(T, self.handle)[0]),
            tuple(n),
            None if self.hinge is None else tuple(_apply(T, self.hinge)[0]),
            self.z,
        )

    def tangent(self) -> np.ndarray:
        """Along the door, level, from the handle toward the hinge side (seen from the chair: its left here)."""
        n = np.asarray(self.normal)
        t = np.array([n[1], -n[0], 0.0])  # the normal turned -90 deg about up
        if self.hinge is not None and float(np.dot(np.asarray(self.hinge) - self.handle, t)) < 0:
            t = -t
        return t

    def door_span(self, width=None) -> tuple[float, float]:
        """The door's two ends as distances along tangent() from the handle: (free edge, hinge)."""
        if width is None:
            width = (
                DOOR_WIDTH_M
                if self.hinge is None
                else float(np.dot(np.asarray(self.hinge) - self.handle, self.tangent()))
            )
        return -DOOR_PAST_HANDLE_M, width

    def lines(self, width=None) -> list[np.ndarray]:
        """What a guide draws, as 3D polylines in this front's frame: the door's outline and the handle bar."""
        h, t = np.asarray(self.handle), self.tangent()
        a, b = self.door_span(width)
        z0, z1 = self.z
        corners = [h + t * s for s in (a, b)]
        door = np.array(
            [
                [*corners[0][:2], z0],
                [*corners[1][:2], z0],
                [*corners[1][:2], z1],
                [*corners[0][:2], z1],
                [*corners[0][:2], z0],
            ]
        )
        bar = np.array([[h[0], h[1], h[2] - HANDLE_HALF_M], [h[0], h[1], h[2] + HANDLE_HALF_M]])
        return [door, bar]

    def face(self, T_base_arm, width=None, label="fridge") -> Face:
        """As ramms_ui_tools' Face in base_link: centred on the door, its yaw the outward normal."""
        f = self.moved(T_base_arm)
        a, b = f.door_span(width)
        c = np.asarray(f.handle) + f.tangent() * (a + b) / 2.0
        return Face(float(c[0]), float(c[1]), math.atan2(f.normal[1], f.normal[0]), b - a, 0.45, label)


def spot_for(face: Face, goal: Pose2D, tolerance: Tolerance, footprint: Footprint = FOOTPRINT) -> Spot:
    """The Spot whose goal by `face` is `goal` (base_link in the face's frame W): the reference placement as a spot."""
    rel = face.frame.inverse() * goal
    c, s = math.cos(rel.yaw), math.sin(rel.yaw)
    fx, fy = footprint.front, footprint.centre[1]
    return Spot(
        standoff=rel.x + (c * fx - s * fy),
        left=-(rel.y + (s * fx + c * fy)),
        heading_deg=math.degrees(rel.yaw - math.pi),
        tolerance=tolerance,
    )


def project(T_cam_X, K, pts) -> np.ndarray | None:
    """3D points (frame X) to pixels through camera pose T_cam_X (camera <- X, optical); None when any is behind."""
    p = _apply(T_cam_X, pts)
    if np.any(p[:, 2] < 0.05):
        return None
    uv = p[:, :2] / p[:, 2:3]
    return uv @ np.asarray(K)[:2, :2].T + np.asarray(K)[:2, 2]


# ---------------------------------------------------------------------------- the face in odom


def _median_face(faces) -> Face:
    yaw0 = faces[-1].yaw
    yaws = [yaw0 + math.atan2(math.sin(f.yaw - yaw0), math.cos(f.yaw - yaw0)) for f in faces]
    return replace(
        faces[-1],
        x=statistics.median(f.x for f in faces),
        y=statistics.median(f.y for f in faces),
        yaw=statistics.median(yaws),
    )


def _apart(a: Face, b: Face, m: float, deg: float) -> bool:
    """Whether two faces are more than `m` apart or `deg` turned from each other."""
    turn = math.degrees(math.atan2(math.sin(a.yaw - b.yaw), math.cos(a.yaw - b.yaw)))
    return math.hypot(a.x - b.x, a.y - b.y) > m or abs(turn) > deg


def _between(a: Face, b: Face, u: float) -> Face:
    """The face `u` (0..1) of the way from a to b."""
    turn = math.atan2(math.sin(b.yaw - a.yaw), math.cos(b.yaw - a.yaw))
    return replace(b, x=a.x + u * (b.x - a.x), y=a.y + u * (b.y - a.y), yaw=a.yaw + u * turn)


class Tracker:
    """The fridge's face in W and the chair's pose there. `odom()`: base_link in odom now, or None when TF has
    none. With odom, W is odom and the face is fixed there by LOCK_N looks: while the chair drives only its
    odometry moves it (no look-to-look jitter); once the chair is still (watch()) LOCK_N new looks fix it again,
    undoing the odometry's drift. Without, W is the reference placement's base_link and the chair's pose is the
    last fresh measurement's."""

    def __init__(self, odom, clock=time.monotonic, first_look_places=True):
        self.odom, self.clock = odom, clock
        self.face_W = None  # the fixed face in W (odom)
        # the first look places the face at once (below); False: only a fix does (close_line_up: one scene look can
        # take another plane for the door, and the box would jump when the fix comes)
        self.first_look_places = first_look_places
        self.pending = []  # looks (faces in W) toward the next fix
        self.wants_looks = True
        self.last = None  # (face in base_link, monotonic time) of the last measurement
        self.use_odom = None  # decided by the first measurement
        self._still = None  # (pose, since, looked again): the chair's pose since it last moved

    def add(self, face_base: Face, P: Pose2D | None) -> None:
        """A measurement: the face in base_link, and the chair's pose in odom when its frame was taken (or None)."""
        now = self.clock()
        self.last = (face_base, now)
        if self.use_odom is None:
            self.use_odom = P is not None
        if self.use_odom and P is not None and self.wants_looks:
            self.pending.append(face_base.moved(P))
            fix = None
            if len(self.pending) >= 2 and not _apart(self.pending[-2], self.pending[-1], AGREE_M, AGREE_DEG):
                fix = _median_face(self.pending[-2:])  # two looks that agree
            elif len(self.pending) >= LOCK_N:
                fix = _median_face(self.pending[-LOCK_N:])
            if fix is None and self.face_W is None and self.first_look_places:
                # the first look places the face at once (12-10: a look takes ~2.3 s and with the chair off to the
                # side most miss the handle, so waiting for LOCK_N left the screen empty ~40 s); the looks go on and
                # fix it as above, and it moves only if they disagree with it by more than REFIX
                self.face_W = self.pending[-1]
                return
            if fix is not None:
                if self.face_W is not None and not _apart(self.face_W, fix, REFIX_M, REFIX_DEG):
                    fix = self.face_W  # within REFIX of the last fix: nothing moves
                self.face_W, self.pending, self.wants_looks = fix, [], False
                if self._still is not None:
                    self._still = (*self._still[:2], True)  # this still spell is measured

    def watch(self, P: Pose2D | None, now: float) -> None:
        """The chair's odom pose now: once it has stood still STILL_S since it last moved, look again."""
        if not self.use_odom or P is None:
            return
        if self._still is None or (
            math.hypot(P.x - self._still[0].x, P.y - self._still[0].y) > STILL_M
            or abs(math.degrees(math.atan2(math.sin(P.yaw - self._still[0].yaw), math.cos(P.yaw - self._still[0].yaw))))
            > STILL_DEG
        ):
            self._still = (P, now, False)
            return
        # only after a real fix: while the first look's placement waits for its fix the looks are already going on,
        # and restarting them would throw that look away (a look takes ~2.3 s, so the chair is nearly always still
        # STILL_S between looks)
        if not self._still[2] and self.face_W is not None and not self.wants_looks and now - self._still[1] >= STILL_S:
            self.wants_looks, self.pending = True, []
            self._still = (*self._still[:2], True)

    def face(self, ref_face: Face) -> Face | None:
        """The face in W: odom's median; without odom the reference's own (W is then fixed to the microwave)."""
        if self.use_odom:
            return self.face_W
        return ref_face if self.last is not None else None

    def pose(self, ref_face: Face) -> Pose2D | None:
        """The chair's base_link in W now, or None."""
        if self.use_odom:
            return self.odom()
        if self.last is None or self.clock() - self.last[1] > CAMERA_FRESH_S:
            return None
        # W fixed to the fridge as the reference saw it: the chair stands where it sees the face as measured
        return ref_face.frame * self.last[0].frame.inverse()


# ---------------------------------------------------------------------------- the words


def _amount(step) -> str:
    if step.kind in (FORWARD, BACK):
        cm = max(1, round(step.amount * 100))
        return f"{cm} cm" if cm < 100 else f"{step.amount:.1f} m"
    deg = math.degrees(step.amount)
    return ("a little", "", "a quarter turn", "round")[turn_level(deg)]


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


def sentence(parking) -> tuple[str, tuple]:
    """The panel's sentence and its key (re-send when the key changes): the state and the next move's kind, never
    its amount (the band has that, live)."""
    if parking.state == NO_POSE:
        return "Looking for the fridge. Keep the chair still for a moment.", (NO_POSE,)
    if parking.state == PARKED:
        return f"Lined up with the fridge. Press {BUTTON_OPEN}.", (PARKED,)
    if parking.state == SETTLING:
        return "Nearly lined up. Hold still.", (SETTLING,)
    if "come in again" in parking.sentence:
        return parking.sentence, parking.say
    first = parking.steps[0] if parking.steps else None
    move = {FORWARD: "drive forward", BACK: "back up", TURN_LEFT: "turn left", TURN_RIGHT: "turn right"}.get(
        getattr(first, "kind", None), "line up"
    )
    return (
        f"Line the chair up with the fridge: {move}, following the arrows under the camera. "
        f"Or press {BUTTON_ANYWAY}.",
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
            cv2.line(img, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), colour, thick, cv2.LINE_AA)


@dataclass(frozen=True)
class Outline:
    """Polylines in source pixels ((x, y), ...) on the camera image, in a colour token, solid or dashed, with a dark
    halo so they read on a bright door."""

    lines: tuple
    rgb: tuple
    dashed: bool = False
    width: int = 6
    z: float = Z_LAYER

    def draw(self, canvas, layout) -> None:
        w, halo = canvas.px(self.width), canvas.c(style.LETTERBOX)
        x0, y0, x1, y1 = layout.area
        roi = canvas.img[y0:y1, x0:x1]
        for line in self.lines:
            pts = [np.asarray(layout.to_frame(p)) - (x0, y0) for p in line]
            for colour, thick in ((halo, w + canvas.px(4)), (canvas.c(self.rgb), w)):
                if self.dashed:
                    _dashed(roi, pts, colour, thick, canvas.px(22))
                else:
                    cv2.polylines(roi, [np.round(pts).astype(np.int32)], False, colour, thick, cv2.LINE_AA)


@dataclass(frozen=True)
class TopView:
    """A card (in a bottom corner) with the door line from above, chair-fixed and zoomed in, the chair's forward up:
    where the door is (blue) and where it has to be (yellow, dashed), each with a tick out of its face; a ring of the
    tolerance round the target's middle. Points are (x forward, y left) m in base_link."""

    target: tuple  # ((x, y), (x, y)): the door's two ends
    live: tuple | None
    tol_m: float
    span_m: float = 0.5
    ok: bool = False
    corner: str = "right"  # bottom right
    z: float = Z_LAYER + 1

    def draw(self, canvas, layout) -> None:
        S, m = canvas.px(230), canvas.px(14)
        ax0, ay0, ax1, ay1 = layout.area
        cx0, cy0 = (ax1 - m - S if self.corner == "right" else ax0 + m), ay1 - m - S
        canvas.round_rect(cx0, cy0, cx0 + S, cy0 + S, canvas.px(18), style.PANEL_NAVY)
        tgt = np.asarray(self.target, float)
        mid = tgt.mean(axis=0)
        scale = S / self.span_m

        def px(p):  # base_link (x fwd, y left) -> px in the card, the target's middle at the card's centre
            d = np.asarray(p, float) - mid
            return (S / 2 - d[1] * scale, S / 2 - d[0] * scale)

        img = canvas.img[int(cy0) : int(cy0) + S, int(cx0) : int(cx0) + S]  # a view: what is drawn stays in the card
        r = max(2, int(self.tol_m * scale))
        cv2.circle(img, tuple(map(int, px(mid))), r, canvas.c(style.TEXT_SECONDARY), canvas.px(2), cv2.LINE_AA)

        def door(ends, rgb, dashed):
            a, b = (np.asarray(px(e)) for e in ends)
            n = np.array([-(b - a)[1], (b - a)[0]])
            n = n / max(np.linalg.norm(n), 1e-6) * canvas.px(18)
            if n[1] < 0:  # the tick out of the face, toward the chair (down the card)
                n = -n
            c = (a + b) / 2
            thick = canvas.px(7)
            if dashed:
                _dashed(img, [a, b], canvas.c(rgb), thick, canvas.px(14))
            else:
                cv2.line(
                    img,
                    tuple(np.round(a).astype(int)),
                    tuple(np.round(b).astype(int)),
                    canvas.c(rgb),
                    thick,
                    cv2.LINE_AA,
                )
            cv2.line(
                img,
                tuple(np.round(c).astype(int)),
                tuple(np.round(c + n).astype(int)),
                canvas.c(rgb),
                canvas.px(4),
                cv2.LINE_AA,
            )

        door(self.target, style.ACCENT_YELLOW, not self.ok)
        if self.live is not None:
            door(self.live, style.ITEM_BLUE if not self.ok else style.SUCCESS, False)
        canvas.text("From above", cx0 + canvas.px(14), cy0 + canvas.px(10), canvas.px(style.TEXT_MIN), style.WHITE)
        # the chair, as a chevron at the card's bottom: forward is up
        bx, by = S / 2, S - canvas.px(16)
        chev = np.array([[bx - canvas.px(16), by], [bx, by - canvas.px(16)], [bx + canvas.px(16), by]])
        cv2.polylines(img, [np.round(chev).astype(np.int32)], False, canvas.c(style.WHITE), canvas.px(4), cv2.LINE_AA)


@dataclass(frozen=True)
class Gauges:
    """A card (bottom left) with one bar per error: (label, value words, error / tolerance) rows. The good band is the
    middle third (within tolerance), the marker the error, clipped to 3x the tolerance."""

    rows: tuple
    z: float = Z_LAYER + 1

    def draw(self, canvas, layout) -> None:
        W, rh, m = canvas.px(330), canvas.px(74), canvas.px(14)
        ax0, ay0, ax1, ay1 = layout.area
        H = rh * len(self.rows) + canvas.px(16)
        x0, y0 = ax0 + m, ay1 - m - H
        canvas.round_rect(x0, y0, x0 + W, y0 + H, canvas.px(18), style.PANEL_NAVY)
        px = canvas.px(style.TEXT_MIN)
        for i, (label, value, frac) in enumerate(self.rows):
            ty = y0 + canvas.px(10) + i * rh
            canvas.text(label, x0 + canvas.px(16), ty, px, style.WHITE)
            tw, _ = canvas.text_size(value, px)
            canvas.text(value, x0 + W - canvas.px(16) - tw, ty, px, style.WHITE)
            bx0, bx1 = x0 + canvas.px(16), x0 + W - canvas.px(16)
            by = ty + canvas.px(46)
            h = canvas.px(12)
            canvas.round_rect(bx0, by - h / 2, bx1, by + h / 2, h // 2, style.LETTERBOX)
            third = (bx1 - bx0) / 3.0
            ok = abs(frac) <= 1.0
            canvas.round_rect(
                bx0 + third, by - h / 2, bx1 - third, by + h / 2, h // 2, style.SUCCESS if ok else style.OFF
            )
            f = max(-3.0, min(3.0, float(frac)))
            mx = (bx0 + bx1) / 2.0 + f * third / 2.0
            r = canvas.px(13)
            cv2.circle(canvas.img, (int(mx), int(by)), r, canvas.c(style.WHITE), -1, cv2.LINE_AA)
            cv2.circle(canvas.img, (int(mx), int(by)), r, canvas.c(style.ITEM_BLUE), canvas.px(5), cv2.LINE_AA)


@dataclass(frozen=True)
class BigArrow:
    """The next move as one big arrow in the image's middle on a slate disc, its amount under it: "^" forward, "v"
    back, "<" / ">" a turn (drawn curved)."""

    token: str
    text: str
    z: float = Z_LAYER + 1

    def draw(self, canvas, layout) -> None:
        x0, y0, x1, y1 = layout.shown
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        R = canvas.px(104)
        overlay = canvas.img.copy()
        cv2.circle(overlay, (int(cx), int(cy)), R, canvas.c(style.BAND), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.82, canvas.img, 0.18, 0, canvas.img)
        white, s = canvas.c(style.WHITE), canvas.px(70)
        cy -= canvas.px(30)
        ay = cy
        if self.token in ("^", "v"):
            d = -1.0 if self.token == "^" else 1.0  # image y: up is -1
            tail, head = ay - d * s * 0.6, ay + d * s * 0.75
            cv2.line(canvas.img, (int(cx), int(tail)), (int(cx), int(ay)), white, canvas.px(26), cv2.LINE_AA)
            tip = np.array([[cx, head], [cx - s * 0.55, ay - d * s * 0.05], [cx + s * 0.55, ay - d * s * 0.05]])
            cv2.fillPoly(canvas.img, [np.round(tip).astype(np.int32)], white, cv2.LINE_AA)
        else:  # a turn: an arc over the top, its head down at the side it turns to
            left = self.token == "<"
            r = int(s * 0.75)
            cy_arc = ay + r * 0.55
            cv2.ellipse(canvas.img, (int(cx), int(cy_arc)), (r, r), 0, 200, 340, white, canvas.px(22), cv2.LINE_AA)
            ang = math.radians(200 if left else 340)
            ex, ey = cx + r * math.cos(ang), cy_arc + r * math.sin(ang)
            tip = np.array([[ex, ey + s * 0.5], [ex - s * 0.38, ey - s * 0.08], [ex + s * 0.38, ey - s * 0.08]])
            cv2.fillPoly(canvas.img, [np.round(tip).astype(np.int32)], white, cv2.LINE_AA)
        if self.text:  # in a pill under the disc
            canvas.pill(
                self.text,
                cx - canvas.text_size(self.text, canvas.px(34))[0] / 2 - canvas.px(16),
                cy + R + canvas.px(10),
                canvas.px(34),
                style.BAND,
                style.WHITE,
                (16, 6),
            )


# ---------------------------------------------------------------------------- the frame


@dataclass(frozen=True)
class View:
    """Everything one frame needs, in source pixels and base_link: built by the loop, drawn by `overlay`."""

    parking: object  # ramms_ui_tools.parking.Parking
    target_px: tuple  # the reference front's polylines on the camera image (source px)
    live_px: tuple | None  # the live front's, or None
    target_top: tuple  # the reference door's two ends, base_link (x, y)
    live_top: tuple | None
    crop: tuple | None
    tolerance: Tolerance


def _token(step) -> str:
    return {FORWARD: "^", BACK: "v", TURN_LEFT: "<", TURN_RIGHT: ">"}[step.kind]


def overlay(view: View, guide: str = "ghost_top", panel_side: str = "right") -> Overlay:
    """The frame for `view` in style `guide` (STYLES)."""
    p = view.parking
    lined = p.state == PARKED
    layers = [OwnerChip(CHAIR, "", title=TITLE)]
    ghost = guide in ("ghost", "ghost_top")
    if ghost or (guide == "arrow" and view.live_px is not None):
        layers.append(Outline(view.target_px, style.ACCENT_YELLOW, dashed=not lined))
        if view.live_px is not None and ghost:
            layers.append(Outline(view.live_px, style.SUCCESS if lined else style.ITEM_BLUE, width=4))
    if guide in ("top", "ghost_top"):
        layers.append(TopView(view.target_top, view.live_top, view.tolerance.across, ok=lined))
    if guide == "gauges" and p.offset is not None:
        off, tol = p.offset, view.tolerance
        ahead, left, yaw = off.ahead, off.left, math.degrees(off.yaw)
        layers.append(
            Gauges(
                (
                    ("Distance", f"{abs(ahead) * 100:.0f} cm {'close' if ahead > 0 else 'far'}", ahead / tol.along),
                    ("Side", f"{abs(left) * 100:.0f} cm {'left' if left > 0 else 'right'}", -left / tol.across),
                    ("Angle", f"{abs(yaw):.0f}° {'left' if yaw > 0 else 'right'}", -yaw / tol.yaw_deg),
                )
            )
        )
    if guide == "arrow" and p.steps and not lined:
        step = p.steps[0]
        words = hint(step).split(" ", 1)[1]
        layers.append(BigArrow(_token(step), words))
    hints, message = (), ""
    if p.state == NO_POSE:
        message = "Looking for the fridge"
    elif lined:
        layers += [StatusPill("Lined up"), PressBand(BUTTON_OPEN, panel_side)]
    elif p.state == SETTLING:
        hints = ("Hold still",)
    else:
        hints = tuple(hint(s) for s in p.steps[:2]) or ("Hold still",)
    return Overlay(title="", hints=hints, message=message, crop=view.crop, layers=tuple(layers))


def crop_round(target_px, src_w, src_h, aspect=720 / (720 - 2 * 78)):
    """The source region to show: full height, centred on the target, the image area's shape."""
    pts = np.concatenate([np.asarray(line) for line in target_px])
    cx = float(np.clip(pts[:, 0].mean(), 0, src_w))
    w = min(src_w, src_h * aspect)
    x0 = float(np.clip(cx - w / 2, 0, src_w - w))
    return (x0, 0.0, x0 + w, float(src_h))


# ---------------------------------------------------------------------------- the model, per measurement


class Guide:
    """The guide's state: the reference front, the tracker, ParkModel, and the View for any instant."""

    def __init__(
        self,
        ref: Front,
        T_base_arm,
        T_arm_cam,
        K,
        src_size,
        tolerance: Tolerance,
        odom,
        clock=time.monotonic,
        library=None,
    ):
        """`library`: the hook plan library's handles (plan_library entries): lined up is wherever the open hooks
        round the reference (line_up_region); None: within `tolerance` of the reference."""
        self.ref, self.T_base_arm, self.T_arm_cam, self.K = ref, np.asarray(T_base_arm), np.asarray(T_arm_cam), K
        self.width = ref.door_span()[1]
        self.ref_face = ref.face(self.T_base_arm, self.width)
        self.tolerance = tolerance
        self.slices = None if library is None else line_up_region.slices(library)
        self.region = None  # the library's region round the reference (_region)
        self.anchor = None if library is None else line_up_region.anchor_of(ref, self.T_base_arm, self.width)
        self.box_W = None  # with the library: the box to park inside (odom), round the reference
        self.tracker = Tracker(odom, clock)
        self.clock = clock
        self.model = None
        self.model_face = None
        self.parking = None  # the last update's Parking
        self.goal_W = None  # base_link's goal in odom, once the front is fixed
        self.last_front = None  # (Front in arm_mount, its face in base_link)
        T_cam_arm = np.linalg.inv(self.T_arm_cam)
        self.target_px = tuple(
            tuple(map(tuple, uv)) for uv in (project(T_cam_arm, K, L) for L in ref.lines(self.width)) if uv is not None
        )
        self.crop = crop_round(self.target_px, *src_size) if self.target_px else None
        a, b = ref.moved(self.T_base_arm).door_span(self.width)
        fb = ref.moved(self.T_base_arm)
        self.target_top = tuple(tuple((np.asarray(fb.handle) + fb.tangent() * s)[:2]) for s in (a, b))

    def measured(self, front: Front | None, pose: Pose2D | None = None) -> None:
        """A look's front (None: it found none) and the chair's odom pose when its frame was taken."""
        if front is None or (self.tracker.use_odom and not self.tracker.wants_looks):
            return
        face = front.face(self.T_base_arm, self.width)
        self.last_front = (front, face)
        self.tracker.add(face, pose)

    def _ensure_model(self):
        face_W = self.tracker.face(self.ref_face)
        if face_W is None:
            return None
        near = getattr(self.parking, "state", None) not in (None, NO_POSE, "far")
        m, deg = (HELD_M, HELD_DEG) if near else (REMODEL_M, REMODEL_DEG)
        if self.model is None or _apart(face_W, self.model_face, m, deg):
            if self.model_face is not None:  # the outline glides from where it was drawn (draw_face) to the new face
                self._glide = (self._draw_face(), self.clock())
            # the goal: base_link where the reference saw the face, i.e. the reference's chair moved onto this face
            goal = face_W.frame * self.ref_face.frame.inverse()
            self.goal_W = goal  # (the floor box's view draws its box there)
            spot, region = spot_for(face_W, goal, self.tolerance), None
            if self.slices is not None:  # lined up wherever the open hooks; the words still steer to the reference
                spot, region = None, RegionSpot(self._region(), self.anchor, aim="box")
                self.box_W = region.box(face_W)
            self.model, self.model_face = (
                ParkModel(
                    spot,
                    face_W,
                    FOOTPRINT,
                    region=region,
                    task="open the door",
                    settle_s=0.6,
                    aim_deg=12.0,
                    lead_min=0.15,
                    lead_max=0.4,
                    approach_m=0.3,
                ),
                face_W,
            )
        return self.model

    def _region(self):
        """The library's region round the reference, aimed at it: one region and one spot for the whole line-up. The
        library slice nearest the reference's bar (0.328 m for its 0.336), not the looks': the looks' bar heights
        (0.30-0.35 m on the robot) straddle the library's two, and the other slice (0.368 m) doesn't hold the reference,
        so the guide would steer somewhere else than the ghost it draws."""
        if self.region is None:
            aim = line_up_region.placement_of(self.ref)
            self.region, _ = line_up_region.region_for(self.slices, self.ref.handle[2], self.T_base_arm, FOOTPRINT, aim)
        return self.region

    def _draw_face(self) -> Face:
        """The face the live outline is drawn from: the model's, or on its way there for GLIDE_S after a re-fix."""
        glide = getattr(self, "_glide", None)
        if glide is None:
            return self.model_face
        u = (self.clock() - glide[1]) / GLIDE_S
        if u >= 1.0:
            self._glide = None
            return self.model_face
        return _between(glide[0], self.model_face, max(0.0, u))

    def view(self, at: Pose2D | None = None) -> View:
        """The View now. `at`: draw the live front for the chair at this odom pose (the shown camera frame's, so the
        outline moves with the image, not ahead of it), keeping the words as the last update left them."""
        model = self._ensure_model()
        if at is not None and model is not None and self.parking is not None:
            pose, parking = at, self.parking
        else:
            pose = self.tracker.pose(self.ref_face) if model is not None else None
            if model is None:
                from ramms_ui_tools.parking import Parking

                parking = Parking(NO_POSE, footprint=FOOTPRINT)
            else:
                parking = model.update(pose, self.clock())
            self.parking = parking
        live_px = live_top = None
        if pose is not None and self.last_front is not None:
            # the last measured front, carried to now by the chair's motion since (odom), or as measured
            face_now = self._draw_face().moved(pose.inverse())
            front, face_then = self.last_front
            delta = planar(face_now.frame * face_then.frame.inverse())  # base_link(then) -> base_link(now)
            T = np.linalg.inv(self.T_base_arm) @ delta @ self.T_base_arm  # the same, in arm_mount
            live = front.moved(T)
            T_cam_arm = np.linalg.inv(self.T_arm_cam)
            uvs = [project(T_cam_arm, self.K, L) for L in live.lines(self.width)]
            live_px = tuple(tuple(map(tuple, uv)) for uv in uvs if uv is not None) or None
            lb = live.moved(self.T_base_arm)
            a, b = lb.door_span(self.width)
            live_top = tuple(tuple((np.asarray(lb.handle) + lb.tangent() * s)[:2]) for s in (a, b))
        zone = getattr(parking, "zone", None)  # with the library: the words' tolerance there (the region's slack)
        tolerance = self.tolerance if zone is None else zone.tolerance
        return View(parking, self.target_px, live_px, self.target_top, live_top, self.crop, tolerance)


# ---------------------------------------------------------------------------- the floor box's view


def _box_overlay(parking, goal, tolerance, scene, src, pose, tf, box=None):
    """The floor_box style's frame for the scene image `src`: the box at `goal` (odom), its pixels by the camera's TF at
    that image's stamp. `scene`: {"K", "box", "goal"}, the box rebuilt only when the goal moves. `box`: this box (odom)
    instead (the library's region round the reference)."""
    from . import floor_box

    if box is not None:
        scene["box"], scene["goal"] = box, goal
    elif goal is not None and scene["goal"] is not goal:
        scene["box"], scene["goal"] = floor_box.floor_box(goal, tolerance, FOOTPRINT), goal
    T_W_cam = None if src is None else tf("odom", src.header.frame_id, src.header.stamp)
    T_cam_W = None if T_W_cam is None else np.linalg.inv(T_W_cam)
    return floor_box.overlay(parking, scene["box"], pose, T_cam_W, scene["K"], BUTTON_OPEN)


UNSEEN_AFTER = 3  # looks that missed the handle, none found yet: say why there is nothing to show
UNSEEN = "The arm's camera can't see the fridge handle yet. Turn the chair toward the handle, then hold still."


def _unseen(parking, n_meas, n_found):
    """The panel's words while no look has found the handle yet and UNSEEN_AFTER have missed, else None."""
    if parking.state == NO_POSE and n_found == 0 and n_meas >= UNSEEN_AFTER:
        return UNSEEN, ("unseen",)
    return None


def _box_sentence(parking):
    from . import floor_box

    return floor_box.sentence(parking, BUTTON_OPEN, BUTTON_ANYWAY)


# ---------------------------------------------------------------------------- on the robot


def look_once(cam, detector):
    """One of the open's looks, once and without its retries (fridge_hook._door.open_door.detect_handle's `look`):
    SAM 3's instances on the newest wrist frame, then the detector's handle and door fit on that very frame.
    (detection dict or None, the frame or None)."""
    instances, f = cam.sam3_detect() if hasattr(cam, "sam3_detect") else (None, cam.grab())
    if f is None or f.get("base_T_cam") is None:
        return None, f
    if instances is not None and hasattr(detector, "detect_instances"):
        det, _ = detector.detect_instances(instances, f)
        return det, f
    mask = None
    if instances:
        mask = detector.pick_handle_mask(instances, f) if hasattr(detector, "pick_handle_mask") else instances[0][1]
    if mask is None:
        return None, f
    return detector.detect(f["rgb"], f["K"], f["depth_mm"], f["base_T_cam"], box=None, handle_mask=mask), f


def run(
    engine,
    ctx,
    ui,
    cam,
    detector,
    ref: Front,
    guide_style: str,
    tolerance: Tolerance,
    timeout_s: float,
    log,
    scene_topics=None,
    library=None,
):
    """The line-up at the open's start pose, on the UI: until the person presses Open the door (or Open anyway).
    Returns whether the chair was lined up when they pressed. Raises Cancelled on Stop (ui), TimeoutError past
    `timeout_s`. `cam`: the open's WristCamera (grab(), sam3_detect(), tf_buffer, base_frame); `detector`: the open's
    handle detector (fridge_hook._door.open_door.MAKE_DETECTOR()). `scene_topics` (colour, camera_info): the scene
    camera's, for the floor_box style, which shows it instead of the wrist camera (the measurement is the same).
    `library`: the hook plan library's handles: lined up wherever the open hooks round the reference (Guide)."""
    from ramms_ui_tools import ros as uiros
    from rclpy.time import Time
    from scipy.spatial.transform import Rotation

    from fridge_hook._door import common as dc

    def tf(target, source, stamp=None):
        try:
            t = cam.tf_buffer.lookup_transform(target, source, Time() if stamp is None else Time.from_msg(stamp))
            t = t.transform
        except Exception:  # noqa: BLE001 -- tf2's exceptions: none (or not yet at that stamp: the newest)
            if stamp is None:
                return None
            return tf(target, source)
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]).as_matrix()
        T[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
        return T

    def odom(stamp=None):
        """base_link in odom at the camera frame's `stamp` (None: the newest)."""
        T = tf("odom", "base_link", stamp)
        if T is None:
            return None
        return Pose2D(float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))

    f = cam.grab()
    if f["base_T_cam"] is None:
        raise RuntimeError("line-up: no TF for the wrist camera")
    T_base_arm = tf("base_link", cam.base_frame)
    if T_base_arm is None:
        log(f"line-up: no TF base_link <- {cam.base_frame}: gen_1_5's {T_BASE_ARM_GEN15}")
        T_base_arm = _T(*T_BASE_ARM_GEN15)
    size = (f["rgb"].shape[1], f["rgb"].shape[0])
    g = Guide(ref, T_base_arm, f["base_T_cam"], f["K"], size, tolerance, odom, library=library)
    boxed = guide_style == "floor_box"
    if boxed and not scene_topics:
        raise RuntimeError("line-up: the floor_box style needs the scene camera's topics")
    feed = uiros.overlay_feed(ctx, hz=FEED_HZ, logger=engine.get_logger())
    uiros.subscribe_camera(engine, feed, scene_topics[0] if boxed else cam.topics[0])
    scene = {"K": None, "box": None, "goal": None}
    if boxed:
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo

        def on_info(msg):
            scene["K"] = np.asarray(msg.k, float).reshape(3, 3)

        engine.create_action_subscription(CameraInfo, scene_topics[1], on_info, qos_profile_sensor_data)
    lock = threading.Lock()  # the guide is updated on the feed's thread (every frame: the chair's odometry) and fed
    #   measurements on this one
    state = {"view": g.view()}

    def frame(_now):
        src = feed.source  # the Image on screen: the outline drawn for the chair where it was then
        at = odom(src.header.stamp) if g.tracker.use_odom and src is not None else None
        with lock:
            state["view"] = g.view(at=at) if at is not None else g.view()
            if not boxed:
                return overlay(state["view"], guide_style)
            goal, box = g.goal_W, g.box_W
        return _box_overlay(state["view"].parking, goal, tolerance, scene, src, at or odom(), tf, box)

    feed.set_overlay(frame)
    feed.start()
    ui.show_overlay()
    t0, said, said_at, n_meas, n_found, look_s = time.monotonic(), None, 0.0, 0, 0, 0.0
    beat = t0
    try:
        while True:
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError(f"line-up: not lined up in {timeout_s:.0f} s")
            if time.monotonic() - beat >= BEAT_S:  # the orchestrator cancels a run silent for 120 s
                ctx.progress("open", 0.0, "lining up the chair")
                beat = time.monotonic()
            g.tracker.watch(odom(), time.monotonic())
            front = pose = None
            if g.tracker.use_odom is None or g.tracker.wants_looks:  # else odometry alone moves the face
                det, f, t_look = None, None, time.monotonic()
                try:
                    with dc.quiet():  # the look's own lines, about once a second: not in the log
                        det, f = look_once(cam, detector)
                except Exception as error:  # noqa: BLE001 -- one bad frame is a look that found nothing
                    log(f"line-up: detection failed on a frame: {error!r}")
                pose = odom((f or {}).get("stamp"))  # the chair where the look's frame was taken
                n_meas += 1
                look_s = time.monotonic() - t_look
                front = Front.from_det(det)
                n_found += front is not None
            with lock:
                g.measured(front, pose)
                view = g.view()
                state["view"] = view
            text, key = _unseen(view.parking, n_meas, n_found) or (
                sentence(view.parking) if not boxed else _box_sentence(view.parking)
            )
            if key != said and time.monotonic() - said_at >= PANEL_MIN_S:
                button = BUTTON_OPEN if view.parking.state == PARKED else BUTTON_ANYWAY
                ui.send(text, [{"button_id": "open", "label": button}, {"button_id": "stop", "label": "Stop"}])
                said, said_at = key, time.monotonic()
                off = view.parking.offset
                where = (
                    ""
                    if off is None
                    else (
                        f"off {off.ahead * 100:+.1f} cm ahead, {off.left * 100:+.1f} cm left, "
                        f"{math.degrees(off.yaw):+.1f} deg "
                    )
                )
                log(
                    f"line-up: {view.parking.state} {where}({n_found}/{n_meas} looks found the handle, "
                    f"odom {g.tracker.use_odom}, last look {look_s * 1000:.0f} ms)"
                )
            if ui._wait({"open"}, LOOP_S) == "open":  # Stop raises (ui's own cancel)
                lined = view.parking.state == PARKED
                log(f"line-up: Open pressed, {'lined up' if lined else 'NOT lined up (open anyway)'}")
                return lined
    finally:
        feed.stop()
