"""Layers for the door opens' planning view on the live wrist feed (ui_view): ramms_ui_tools layers (picklable frozen
dataclasses with draw(canvas, layout), drawn in the feed's worker process).

PathPreview, Reticle, project_path and short_reason are copied from Alex's grab progress view (fridge_peering_mode,
grab_progress.py on feature/11-grab-ui-speed, 12-09), so the grab and the doors read the same: a candidate being checked
marches as dashes, a refused one fades out in grey, the one taken goes solid and then a faint rail. Added here: BEST
(the best option so far, solid white under the one being checked) and FromAbove (the routes from above in a corner,
for the parts the wrist camera can't see).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from ramms_ui_tools import style
from ramms_ui_tools.render import Z_BOXES

TRYING, REJECTED, ACCEPTED, RAIL, BEST = "trying", "rejected", "accepted", "rail", "best"
NEAR_M = 0.12  # a path is clipped where it comes nearer the camera than this (the wrist camera rides on the arm)
REJECT_S = 0.35  # a refused option fades out over this
ACCEPT_S = 0.4  # the option taken: solid for this long, then a rail
RAIL_ALPHA = 0.45
RAIL_EASE_S = 0.25
MARCH_PX_S = 60.0  # the trying dashes march along the path this fast (px at 720)
DASH_PX, GAP_PX = 20.0, 14.0
Z_PATH = Z_BOXES + 0.5  # over the boxes, under the reticle
Z_RETICLE = Z_BOXES + 1
Z_CARD = Z_BOXES + 2


def short_reason(why: str) -> str:
    """Two or three words for a refused option, from its line ("Out of reach", "No plan", "Too tight", ...)."""
    w = str(why).lower()
    for keys, words in (
        (("no local ik", "no ik", "can't reach", "out of reach", "unreachable"), "Out of reach"),
        (("jump", "flip"), "Joint flip"),
        (("limit",), "Joint limit"),
        (("curobo", "no plan"), "No plan"),
        (("wall", "door", "collid", "clear", "hit"), "Too tight"),
    ):  # fmt: skip
        if any(k in w for k in keys):
            return words
    return "Blocked"


def project_path(pts_S, T_cam_S, K, near: float = NEAR_M) -> tuple:
    """The 3D polyline pts_S (N x 3, the arm's base frame) on an image whose camera is at T_cam_S (base to the optical
    frame) with intrinsics K: ((u, v), ...) runs in source px, clipped where it comes nearer the camera than `near`
    (a segment crossing it is cut there). () when nothing is in front."""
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


def _dashes(Q, canvas, offset):
    """The dashed pieces of the polyline Q (frame px), the dash pattern moved `offset` px along it."""
    period = canvas.px(DASH_PX) + canvas.px(GAP_PX)
    pts, s = _resample(Q, max(1.0, canvas.px(3)))
    on = ((s - offset) % period) < canvas.px(DASH_PX)
    segs, cur = [], []
    for p, o in zip(pts, on):  # noqa: B905
        if o:
            cur.append(p)
        elif cur:
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    return [np.asarray(g) for g in segs if len(g) > 1]


@dataclass(frozen=True)
class PathPreview:
    """An option's path on the image: `runs` of SOURCE px points. TRYING: dashes marching along it (ROLE_PROGRESS on
    a dark edge); REJECTED: the dashes in the quieter text colour, fading out over REJECT_S; ACCEPTED: solid for
    ACCEPT_S, then easing into a RAIL at RAIL_ALPHA; BEST: solid white on a dark edge (the best so far, under the one
    being checked). A dot marks the end."""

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
        lines = [np.array([layout.to_frame(p) for p in r], dtype=float) for r in self.runs]
        lines = [P for P in lines if len(P) > 1]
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
        ink = {REJECTED: style.ROLE_TEXT_SECONDARY, BEST: style.WHITE}.get(self.state, style.ROLE_PROGRESS)
        rail = self.state == RAIL or (self.state == ACCEPTED and self.age_s > ACCEPT_S)
        t = max(2, canvas.px(5))
        edge = 0 if rail else t + max(2, canvas.px(4))
        shift = 4  # sub-pixel points: the dashes march smoothly
        k = float(1 << shift)
        dark, c = canvas.c(style.DARK_TEXT), canvas.c(ink)
        for P in lines:
            Q = P - (x0, y0)
            if self.state in (TRYING, REJECTED):
                off = self.age_s * canvas.px(MARCH_PX_S) if self.state == TRYING else 0.0
                segs = [np.round(g * k).astype(np.int32) for g in _dashes(Q, canvas, off)]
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
class Reticle:
    """A ring on the handle, in SOURCE px (centre, radius): yellow (what the arm is going for) on a dark outline,
    four ticks pointing in, a dot at its centre. Not drawn when its centre is off the shown image."""

    center: tuple[float, float]
    radius: float
    z: float = Z_RETICLE

    MIN_R, MAX_R = 18, 300  # px at 720

    def draw(self, canvas, layout) -> None:
        cx, cy = layout.to_frame(self.center)
        if not layout.in_image((cx, cy)):
            return
        r = float(self.radius) * layout.scale[0]
        r = min(max(r, canvas.px(self.MIN_R)), canvas.px(self.MAX_R))
        t = max(2, canvas.px(4))
        o = t + max(2, canvas.px(3))
        c = (int(round(cx)), int(round(cy)))
        dark, ink = canvas.c(style.DARK_TEXT), canvas.c(style.ROLE_SELECTED)
        tick = max(canvas.px(10), int(r * 0.28))
        segs = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p0 = (int(round(cx + dx * (r + tick * 0.6))), int(round(cy + dy * (r + tick * 0.6))))
            p1 = (int(round(cx + dx * (r - tick * 0.4))), int(round(cy + dy * (r - tick * 0.4))))
            segs.append((p0, p1))
        rr = int(round(r))
        for colour, width in ((dark, o), (ink, t)):
            cv2.circle(canvas.img, c, rr, colour, width, cv2.LINE_AA)
            for p0, p1 in segs:
                cv2.line(canvas.img, p0, p1, colour, width, cv2.LINE_AA)
        d = max(3, canvas.px(6))
        cv2.circle(canvas.img, c, d + max(1, canvas.px(2)), dark, -1, cv2.LINE_AA)
        cv2.circle(canvas.img, c, d, ink, -1, cv2.LINE_AA)


RING_M = 0.04  # the ring's radius on the handle (a fridge handle is 33 cm long: a ring round all of it says less)


def reticle(handle_S, T_cam_S, K, min_z: float = 0.05) -> Reticle | None:
    """The handle's Reticle: its centre projected, RING_M across at its depth. None behind the camera."""
    T = np.asarray(T_cam_S, dtype=float)
    p = T[:3, :3] @ np.asarray(handle_S, dtype=float)[:3] + T[:3, 3]
    if float(p[2]) < min_z:
        return None
    u = float(K[0, 0] * p[0] / p[2] + K[0, 2])
    v = float(K[1, 1] * p[1] / p[2] + K[1, 2])
    return Reticle((u, v), float(K[0, 0]) * RING_M / float(p[2]))


CARD_PX = 230  # the "From above" card's side, px at 720


@dataclass(frozen=True)
class FromAbove:
    """A card in the image area's bottom right, above the pill (clear of the steps and the pills at the top): the
    scene from above (forward up the card, the arm's left to the left), the arm's base, the closed door, the handle,
    and the options' paths: `paths` ((points xy, state), ...) in the PathPreview states (BEST solid white, TRYING
    dashed, ACCEPTED solid, REJECTED grey). Points in m, the arm's base frame. A legend at its foot says which line
    is which."""

    paths: tuple = ()
    handle: tuple | None = None
    door: tuple | None = None  # (hinge xy, free edge xy)
    z: float = Z_CARD

    def draw(self, canvas, layout) -> None:
        _, _, ax1, ay1 = layout.area
        S, m = canvas.px(CARD_PX), canvas.px(16)
        th = canvas.text_size("Ag", canvas.px(style.TEXT_MIN))[1]
        pill_h = th + 2 * canvas.px(9)  # the WaitPill's (progress.WaitPill), at the foot: the card sits above it
        x0, y0 = ax1 - m - S, ay1 - canvas.px(22) - pill_h - canvas.px(12) - S
        canvas.round_rect(x0, y0, x0 + S, y0 + S, canvas.px(18), style.ROLE_SURFACE)
        px = canvas.px(style.TEXT_MIN * 0.75)
        canvas.text("From above", x0 + canvas.px(14), y0 + canvas.px(10), px, style.ROLE_TEXT_SECONDARY)
        legend_h = canvas.px(30)
        top, pad = canvas.px(40), canvas.px(18)
        xy = [np.zeros(2)] + [np.asarray(p, float) for p in (self.door or ())]
        if self.handle is not None:
            xy.append(np.asarray(self.handle, float))
        for pts, _ in self.paths:
            xy += [np.asarray(p, float) for p in pts]
        xy = np.array(xy)
        lo, hi = xy.min(0), xy.max(0)
        h = S - top - pad - legend_h
        scale = min(S - 2 * pad, h) / max(float((hi - lo).max()), 0.3)
        mid = (lo + hi) / 2
        cx, cy = x0 + S / 2, y0 + top + h / 2

        def to_px(p):  # x forward -> up the card, y left -> left on the card
            p = np.asarray(p, float)
            return np.array([cx - (p[1] - mid[1]) * scale, cy - (p[0] - mid[0]) * scale])

        light, dark = canvas.c(style.ROLE_TEXT_SECONDARY), canvas.c(style.DARK_TEXT)
        if self.door is not None:
            a, b = (tuple(int(v) for v in to_px(p)) for p in self.door)
            cv2.line(canvas.img, a, b, light, canvas.px(5), cv2.LINE_AA)
            cv2.circle(canvas.img, a, canvas.px(5), light, -1, cv2.LINE_AA)
        t = max(2, canvas.px(3))
        for pts, state in self.paths:
            if len(pts) < 2:
                continue
            Q = np.array([to_px(p) for p in pts])
            ink = {REJECTED: style.ROLE_TEXT_SECONDARY, BEST: style.WHITE}.get(state, style.ROLE_PROGRESS)
            segs = _dashes(Q, canvas, 0.0) if state in (TRYING, REJECTED) else [Q]
            segs = [np.round(g * 16).astype(np.int32) for g in segs]
            cv2.polylines(canvas.img, segs, False, dark, t + canvas.px(3), cv2.LINE_AA, 4)
            cv2.polylines(canvas.img, segs, False, canvas.c(ink), t, cv2.LINE_AA, 4)
        base = tuple(int(v) for v in to_px((0.0, 0.0)))
        cv2.circle(canvas.img, base, canvas.px(9), canvas.c(style.WHITE), -1, cv2.LINE_AA)
        cv2.circle(canvas.img, base, canvas.px(6), canvas.c(style.ROLE_PROGRESS), -1, cv2.LINE_AA)
        if self.handle is not None:
            hp = tuple(int(v) for v in to_px(self.handle))
            cv2.circle(canvas.img, hp, canvas.px(8), dark, -1, cv2.LINE_AA)
            cv2.circle(canvas.img, hp, canvas.px(6), canvas.c(style.ROLE_SELECTED), -1, cv2.LINE_AA)
        # the legend: which line is which
        ly, lx = y0 + S - legend_h + canvas.px(4), x0 + canvas.px(14)
        for state, word in ((BEST, "best so far"), (TRYING, "checking")):
            ink = canvas.c(style.WHITE if state == BEST else style.ROLE_PROGRESS)
            y = ly + canvas.px(9)
            L = canvas.px(22)
            if state == BEST:
                cv2.line(canvas.img, (lx, y), (lx + L, y), ink, t, cv2.LINE_AA)
            else:
                for s in range(0, L, canvas.px(9)):
                    cv2.line(canvas.img, (lx + s, y), (lx + min(s + canvas.px(5), L), y), ink, t, cv2.LINE_AA)
            w, _ = canvas.text(word, lx + L + canvas.px(6), ly, canvas.px(15), style.ROLE_TEXT_SECONDARY)
            lx += L + canvas.px(6) + w + canvas.px(14)
