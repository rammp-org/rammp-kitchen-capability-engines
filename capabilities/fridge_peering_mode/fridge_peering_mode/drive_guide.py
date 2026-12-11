"""The chair guides of the grab pipeline (docs/grab-pipeline-spec.md): what the feed and the panel
show while the user drives the chair during a grab.

    step 2, drive    the pre-look pose is out of the arm's reach from where the chair is: drive
                     forward (or back) until base_link is target_m from the fridge front.
                     Guides.drive(target_m, now_m)
    step 4, back off the gripper has closed on the item and the stick is the user's: back up
                     remaining_m more, then the arm goes home by itself. Guides.backoff(remaining_m)

Each returns a DriveGuide: the words (a hint for the info band, a title, the panel's sentence) and
the layers drawn on the feed, in the demo's UI style (ramms_ui_tools, docs/STYLE_GUIDE.md):

    info band   DriveBand: the way to drive (a triangle, as the hints' arrows), how far in words
                ("0.15 m forward"), and a track filled ROLE_PROGRESS as the chair gets there,
                ending on a target ring (drive) or a house (back off: the arm goes home)
    image       the toolkit's MiniMap (example 10), chair-up: the chair now (white outline), where
                it should end (yellow: the target of the user's driving, as a selected item is),
                the fridge (slate, its front thicker) ahead of it
    cue         DriveCue at the image's foot, live to the cm (reviewer round 3, (b)): a big arrow
                and "Forward 8 cm" -> "5 cm" -> "2 cm", then "Hold!" on SUCCESS green with a tick
                in the band (back off: "Back 8 cm" ... then "Clear!"); the cm change once the true
                value is 0.75 cm away (odometry noise doesn't flicker them)
    banner      "Resuming…" (the toolkit's StatusPill) the moment the chair stops in the band
                (STOP_M over STOP_S: the drive-in's auto-grab then starts the arm), "Going home…"
                once the back-off is done; the feed keeps it after the guide until the arm moves
                (grab_progress.GrabTracker.banner)

The info band's and the panel's distances are rounded as example 10 rounds them (5 cm under 0.3 m,
10 cm under 1 m) and change only once the true value is 3/4 of a rounding step away, so odometry
noise doesn't flicker the words.
"There" is within tolerance_m, and left only past 1.5 times it.

Frames: distances are along the fridge front's normal, from its plane to base_link (the chair's
drive frame; the MiniMap's footprint is base_link's, ramms_ui_tools.parking.CHAIR), the chair
assumed square to the fridge. The shelf feed draws a guide over whatever the screen shows
(shelf_io.ShelfFeed.set_guide); RosIo.show_drive / show_backoff are the calls the pipeline makes.

Pure: numpy, cv2 and the toolkit. No ROS.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np
from ramms_ui_tools import Overlay, style
from ramms_ui_tools.parking import (
    MAP_PX,
    Face,
    Footprint,
    MiniMap,
    Pose2D,
    StatusPill,
    metres,
    metres_step,
)
from ramms_ui_tools.render import Z_BANDS, Z_LAYER

# gen_1_5 chair outline in base_link (drive-axle centered, footrests included: front 0.61 m,
# back -0.59 m, +/-0.34 m wide; parking.CHAIR defaults to flatbot's front=1.10 m).
GEN15_FOOTPRINT = Footprint(back=-0.59, front=0.61, right=-0.34, left=0.34)

FORWARD, BACK, THERE = "forward", "back", "there"
DRIVE, BACKOFF = "drive", "backoff"
TARGET, HOME = "target", "home"  # the track's end: where the chair stops, the arm going home
TOLERANCE_M = 0.03  # "there" within this of the target
EXIT_FACTOR = 1.5  # ... and no longer there only past this times it
FRIDGE_WIDTH_M = 0.45  # the fridge on the map (node.py fridge_width_m)
FRIDGE_DEPTH_M = 0.45  # its body behind the front (obstacle_body_depth_m)
MIN_SPAN_M = 1.6  # the map's least span (m from the chair's centre to the card's top)
Z_DRIVE_BAND = Z_BANDS + 1  # over the info band
CM_HYST = 0.75  # the cue's cm change once the true value is this many cm from the shown one
STOP_S, STOP_M = 0.3, 0.004  # stopped: moved less than STOP_M over the last STOP_S
RESUMING, GOING_HOME = "Resuming…", "Going home…"


@dataclass(frozen=True)
class DriveBand:
    """The info band while the user drives: the way (`arrow`: "^" forward, "v" back, "" stop), the
    words, and a track from the words to the band's right end, filled `fraction` (None: no
    track), ending on `end` (TARGET or HOME). White on slate; the fill ROLE_PROGRESS on
    ROLE_PROGRESS_TRACK. Words 34 px, shrunk to fit but never under 28: the track gives way."""

    arrow: str
    words: str
    fraction: float | None = None
    end: str = TARGET
    z: float = Z_DRIVE_BAND

    MIN_TRACK = 140  # px at 720: the shortest track still drawn

    def draw(self, canvas, layout) -> None:
        if not layout.info_h:
            return
        y0, y1 = layout.height - layout.info_h, layout.height
        ym = (y0 + y1) / 2.0
        canvas.band(y0, y1, style.ROLE_SURFACE)
        pad, icon, gap, glyph = canvas.px(24), canvas.px(30), canvas.px(16), canvas.px(36)
        x = pad
        if self.arrow:
            canvas.arrow(self.arrow, x, ym, icon, style.ROLE_TEXT)
            x += icon + gap
        elif self.words:  # stop: a bar (only when words like "Stop here" are shown)
            canvas.fill(x, ym - canvas.px(5), x + icon, ym + canvas.px(5), style.ROLE_TEXT)
            x += icon + gap
        room = canvas.w - x - pad
        if self.fraction is not None:
            room -= canvas.px(self.MIN_TRACK) + gap + glyph
        tw = 0
        if self.words:
            px = canvas.px(style.TEXT_HINT)
            while px > canvas.px(style.TEXT_MIN) and canvas.text_size(self.words, px)[0] > room:
                px -= 1
            tw, _th = canvas.text(self.words, x, ym - canvas.text_size(self.words, px)[1] / 2.0, px)
        if self.fraction is None:
            return
        ex = canvas.w - pad - glyph / 2.0  # the end glyph's centre
        tx0 = (x + tw + gap + canvas.px(8)) if self.words else (x + canvas.px(8))
        tx1 = ex - glyph / 2.0 - gap
        if tx1 - tx0 < canvas.px(40):
            return  # no room: the words alone
        h = canvas.px(12)
        canvas.round_rect(tx0 - h / 2, ym - h / 2, tx1 + h / 2, ym + h / 2, h // 2,
                          style.ROLE_PROGRESS_TRACK)  # fmt: skip
        f = min(max(float(self.fraction), 0.0), 1.0)
        xf = tx0 + (tx1 - tx0) * f
        if xf - tx0 >= 1:
            canvas.round_rect(tx0 - h / 2, ym - h / 2, xf + h / 2, ym + h / 2, h // 2,
                              style.ROLE_PROGRESS)  # fmt: skip
        r = canvas.px(9)
        cv2.circle(canvas.img, (int(round(xf)), int(round(ym))), r, canvas.c(style.ROLE_TEXT), -1,
                   cv2.LINE_AA)  # fmt: skip
        (_home if self.end == HOME else _target)(canvas, ex, ym, glyph, style.ROLE_TEXT)


def _target(canvas, cx, ym, size, ink) -> None:
    """A ring with a dot: where the chair stops."""
    t = max(2, canvas.px(4))
    c, p = canvas.c(ink), (int(round(cx)), int(round(ym)))
    cv2.circle(canvas.img, p, max(3, int(round(size * 0.42))), c, t, cv2.LINE_AA)
    cv2.circle(canvas.img, p, max(2, int(round(size * 0.14))), c, -1, cv2.LINE_AA)


def _home(canvas, cx, ym, size, ink) -> None:
    """A house, outlined: the arm goes home."""
    s, t = size / 2.0, max(2, canvas.px(4))
    pts = np.array(
        [
            [cx - 0.8 * s, ym - 0.1 * s],
            [cx, ym - 0.85 * s],
            [cx + 0.8 * s, ym - 0.1 * s],
            [cx + 0.6 * s, ym - 0.1 * s],
            [cx + 0.6 * s, ym + 0.8 * s],
            [cx - 0.6 * s, ym + 0.8 * s],
            [cx - 0.6 * s, ym - 0.1 * s],
        ]
    )
    cv2.polylines(canvas.img, [np.round(pts).astype(np.int32)], True, canvas.c(ink), t,
                  cv2.LINE_AA)  # fmt: skip


@dataclass(frozen=True)
class DriveCue:
    """The live readout at the image's foot: a slate card with a big arrow ("^" forward, "v"
    back) and the words ("Forward 8 cm"); `there`: SUCCESS green with dark text and a tick
    ("Hold!"): the word says it, the tick shows it, the colour agrees (docs/STYLE_GUIDE.md)."""

    arrow: str
    words: str
    there: bool = False
    beside_map: bool = True  # centred in the room left of the MiniMap's bottom-right card
    z: float = Z_LAYER + 1

    def draw(self, canvas, layout) -> None:
        ax0, _, ax1, ay1 = layout.area
        m = canvas.px(16)
        right = ax1 - (canvas.px(MAP_PX) + canvas.px(12) if self.beside_map else 0)
        icon, gap, padx, pady = canvas.px(64), canvas.px(18), canvas.px(26), canvas.px(14)
        px = canvas.fit_px(self.words, canvas.px(56), (right - ax0) - 2 * m - icon - gap - 2 * padx)
        tw, th = canvas.text_size(self.words, px)
        w, h = padx + icon + gap + tw + padx, max(icon, th) + 2 * pady
        x0 = max(ax0 + m, (ax0 + right - w) / 2.0)
        y0 = ay1 - canvas.px(20) - h
        fill = style.SUCCESS if self.there else style.ROLE_SURFACE
        ink = style.ROLE_TEXT_ON_ACCENT if self.there else style.ROLE_TEXT
        canvas.round_rect(x0, y0, x0 + w, y0 + h, canvas.px(22), fill)
        ym = y0 + h / 2.0
        if self.there:
            _tick(canvas, x0 + padx + icon / 2.0, ym, icon * 0.8, ink)
        elif self.arrow:
            canvas.arrow(self.arrow, x0 + padx, ym, icon, ink)
        canvas.text(self.words, x0 + padx + icon + gap, ym - th / 2.0, px, ink)


def _tick(canvas, cx, cy, size, ink) -> None:
    s = size / 2.0
    pts = np.array(
        [[cx - 0.8 * s, cy], [cx - 0.25 * s, cy + 0.55 * s], [cx + 0.8 * s, cy - 0.6 * s]]
    )
    cv2.polylines(canvas.img, [np.round(pts).astype(np.int32)], False, canvas.c(ink),
                  max(3, canvas.px(9)), cv2.LINE_AA)  # fmt: skip


@dataclass(frozen=True)
class DriveGuide:
    """One moment of a chair guide: its words, the panel's sentence and the feed's layers."""

    kind: str  # DRIVE or BACKOFF
    state: str  # FORWARD, BACK or THERE
    to_go_m: float  # the true distance still to drive: + forward, - back
    shown_m: float  # the distance as the words say it (rounded, sticky)
    fraction: float | None  # how much of the way is done (the band's track)
    title: str
    hint: str  # the info band's words, an arrow first ("^ 0.15 m forward"), or "Stop here"
    sentence: str  # the panel
    goal: Pose2D | None = None  # where the chair should end, in base_link now (the map)
    face: Face | None = None  # the fridge's front, in base_link now (the map)
    span: float = MIN_SPAN_M
    footprint: Footprint = GEN15_FOOTPRINT
    cm: int = 0  # the cue's live distance, whole cm (sticky by CM_HYST)
    stopped: bool = False  # the chair has stopped (STOP_M over STOP_S)

    @property
    def there(self) -> bool:
        return self.state == THERE

    @property
    def cue_words(self) -> str:
        """ "Forward 8 cm", "Back 3 cm", "Hold!" (drive, in the band), "Clear!" (back off)."""
        if self.there:
            return "Hold!" if self.kind == DRIVE else "Clear!"
        return f"{'Forward' if self.state == FORWARD else 'Back'} {max(1, self.cm)} cm"

    @property
    def banner(self) -> str:
        """ "Resuming…" once the chair has stopped in the drive's band; "Going home…" once the
        back-off is done; else ""."""
        if self.there and self.kind == BACKOFF:
            return GOING_HOME
        if self.there and self.stopped:
            return RESUMING
        return ""

    def cue(self) -> DriveCue:
        arrow = {FORWARD: "^", BACK: "v"}.get(self.state, "")
        return DriveCue(arrow, self.cue_words, self.there, beside_map=self.goal is not None)

    @property
    def say(self) -> tuple:
        """Changes only when the panel's sentence should be re-sent."""
        return (self.kind, self.state, self.shown_m)

    def band(self) -> DriveBand:
        # DriveCue already displays the big arrow + cm text; keep the bottom band as a clean
        # single progress track without repeating the distance text.
        return DriveBand("", "", self.fraction, HOME if self.kind == BACKOFF else TARGET)

    def layers(self, top: bool = True) -> tuple:
        """The band (progress track), the cue (single big arrow + cm), the banner, and the map."""
        out = [self.band(), self.cue()]
        if self.banner:
            out.append(StatusPill(self.banner))
        if self.goal is not None:
            out.append(MiniMap(self.footprint, self.goal, self.face, self.span, top=top))
        return tuple(out)

    def apply(self, overlay: Overlay | None = None) -> Overlay:
        """`overlay` with the guide: title, single DriveCue, clean progress track, and MiniMap
        (suppressing duplicate MessagePill text while the guide is up)."""
        ov = overlay or Overlay()
        return replace(
            ov,
            title=self.title,
            hints=(),
            message="",
            countdown=None,
            layers=ov.layers + self.layers(top=not self.banner),
        )


class _Sticky:
    """A distance as shown: it changes only once the true value is 3/4 of a rounding step away
    from it (ramms_ui_tools.parking's rule), so "0.4 m" doesn't flicker with "0.3 m"."""

    def __init__(self):
        self.shown = None

    def __call__(self, a: float) -> float:
        a = abs(float(a))
        if self.shown is None or abs(a - self.shown) > 0.75 * metres_step(self.shown):
            step = metres_step(a)
            self.shown = max(step, round(a / step) * step)
        return self.shown


class _StickyCm:
    """A distance in whole cm as the cue shows it: it changes only once the true value is CM_HYST
    cm from it."""

    def __init__(self):
        self.shown = None

    def __call__(self, a: float) -> int:
        cm = abs(float(a)) * 100.0
        if self.shown is None or abs(cm - self.shown) >= CM_HYST:
            self.shown = int(round(cm))
        return self.shown


class Guides:
    """The guides' state through one grab: the start of each way (the track's 0), the sticky
    distance, whether the chair is there (with hysteresis), whether it has stopped. One per run;
    reset() between guides is automatic when the kind changes. `clock`: monotonic seconds."""

    def __init__(
        self,
        tolerance_m: float = TOLERANCE_M,
        fridge_width_m: float = FRIDGE_WIDTH_M,
        fridge_depth_m: float = FRIDGE_DEPTH_M,
        footprint: Footprint = GEN15_FOOTPRINT,
        clock=time.monotonic,
    ):
        if not tolerance_m > 0.0:
            raise ValueError(f"tolerance_m must be > 0, got {tolerance_m}")
        self.tol = float(tolerance_m)
        self.fridge = (float(fridge_width_m), float(fridge_depth_m))
        self.footprint = footprint
        self._clock = clock
        self.reset()

    def reset(self) -> None:
        self._kind, self._start, self._there = None, None, False
        self._sticky, self._cm = _Sticky(), _StickyCm()
        self._seen = deque()  # (t, to_go): the last STOP_S and one before

    def _stopped(self, to_go: float) -> bool:
        """Whether the chair has moved less than STOP_M over the last STOP_S (a full window)."""
        t = self._clock()
        seen = self._seen
        seen.append((t, float(to_go)))
        while len(seen) > 2 and seen[1][0] <= t - STOP_S:
            seen.popleft()
        if t - seen[0][0] < STOP_S:
            return False
        vals = [v for _, v in seen]
        return max(vals) - min(vals) < STOP_M

    def _begin(self, kind: str, start: float) -> None:
        if kind != self._kind:
            self.reset()
            self._kind = kind
        if self._start is None or abs(start) > abs(self._start):
            self._start = start  # the way's longest: the track never runs backwards past 0

    def _fraction(self, left: float) -> float:
        whole = abs(self._start or 0.0)
        return 1.0 if whole < 1e-6 else min(max(1.0 - abs(left) / whole, 0.0), 1.0)

    def drive(self, target_m: float, now_m: float) -> DriveGuide:
        """Step 2: base_link is now_m from the fridge front and should be target_m (m, along the
        front's normal). Forward when now_m is the larger."""
        to_go = float(now_m) - float(target_m)
        self._begin(DRIVE, to_go)
        self._there = abs(to_go) <= self.tol * (EXIT_FACTOR if self._there else 1.0)
        shown = self._sticky(to_go)
        if self._there:
            state, hint = THERE, "Stop here"
            title, sentence = "In place", "Stop here."
        elif to_go > 0:
            state, hint = FORWARD, f"^ {metres(shown)} forward"
            title = "Drive closer"
            sentence = f"Drive forward {metres(shown)}. The arm reaches in once the chair is there."
        else:
            state, hint = BACK, f"v {metres(shown)} back"
            title = "Back up a little"
            sentence = f"Back up {metres(shown)}: the fridge is too close for the arm."
        return DriveGuide(
            DRIVE,
            state,
            to_go,
            shown,
            1.0 if self._there else self._fraction(to_go),
            title,
            hint,
            sentence,
            goal=Pose2D(to_go, 0.0, 0.0),
            face=self._face(float(now_m)),
            span=self._span(float(now_m), to_go),
            footprint=self.footprint,
            cm=self._cm(to_go),
            stopped=self._stopped(to_go),
        )

    def backoff(self, remaining_m: float, fridge_m: float | None = None) -> DriveGuide:
        """Step 4: back up remaining_m more (m) before the arm homes; fridge_m: base_link's
        distance from the fridge front now, for the map (None: the map shows no fridge)."""
        left = max(float(remaining_m), 0.0)
        self._begin(BACKOFF, -left)
        self._there = left <= 0.0
        shown = self._sticky(left)
        if self._there:
            state, hint, title = THERE, "Stop here", "Going home"
            sentence = "Stop here. The arm is going home."
        else:
            state, hint, title = BACK, f"v {metres(shown)} back", "Back up"
            sentence = (
                f"Back up {metres(shown)}. The arm goes home once the chair is clear of the fridge."
            )
        return DriveGuide(
            BACKOFF,
            state,
            -left,
            shown,
            self._fraction(left),
            title,
            hint,
            sentence,
            goal=Pose2D(-left, 0.0, 0.0),
            face=None if fridge_m is None else self._face(float(fridge_m)),
            span=self._span(0.0 if fridge_m is None else float(fridge_m), -left),
            footprint=self.footprint,
            cm=self._cm(left),
            stopped=self._stopped(-left),
        )

    def _face(self, dist: float) -> Face:
        w, d = self.fridge
        return Face(dist, 0.0, math.pi, w, d, "fridge")

    def _span(self, dist: float, to_go: float) -> float:
        """The map's span: the fridge's far side (or the goal's front) on the card, with room."""
        cx = self.footprint.centre[0]
        far = max(dist + self.fridge[1] if dist > 0 else 0.0, self.footprint.front + to_go)
        return float(min(max(far - cx + 0.15, MIN_SPAN_M), 7.0))


def drive(target_m: float, now_m: float, **kw) -> DriveGuide:
    """Guides().drive(...): one guide with no history (no sticky words, the track from here)."""
    return Guides(**kw).drive(target_m, now_m)


def backoff(remaining_m: float, fridge_m: float | None = None, **kw) -> DriveGuide:
    """Guides().backoff(...): one guide with no history."""
    return Guides(**kw).backoff(remaining_m, fridge_m)


# ------------------------------------------------------------ drive-up lateral alignment guide

ALIGN_TOL_M = 0.08  # +/-8 cm: aligned with target (arm centered on fridge)
ALIGN_EXIT_FACTOR = 1.25  # leave aligned past tol * 1.25 (10 cm) to avoid flicker
ALIGN_SPAN_M = 0.45  # gauge half-span (+/-45 cm)


@dataclass(frozen=True)
class LateralAlignCue:
    """Drive-up lateral alignment card at the bottom of the live wrist feed.

    `offset_m = lat_m - target_m` where `lat_m = front_origin @ axes[1]` (+ = fridge left of
    target -> user moves left; - = fridge right of target -> user moves right). The marker dot
    sits on the LEFT when the arm is too far left (`offset_m < 0`) and glides RIGHTWARD into the
    green center zone as the user steers right (and vice versa).
    """

    offset_m: float
    tol_m: float = ALIGN_TOL_M
    span_m: float = ALIGN_SPAN_M
    aligned: bool = False
    direction: str = ""  # "left", "right", or ""
    cm: int = 0
    z: float = Z_LAYER + 1

    @property
    def words(self) -> str:
        if self.aligned:
            return "Aligned"
        side = "Left" if self.direction == "left" else "Right"
        return f"{side} {max(1, self.cm)} cm"

    def draw(self, canvas, layout) -> None:
        ax0, _, ax1, ay1 = layout.area
        m = canvas.px(16)
        icon, gap = canvas.px(44), canvas.px(14)
        padx, pady = canvas.px(24), canvas.px(12)
        bar_gap, bar_h = canvas.px(12), canvas.px(14)
        max_w = max(canvas.px(220), (ax1 - ax0) - 2 * m)
        px = canvas.fit_px(self.words, canvas.px(44), max_w - icon - gap - 2 * padx)
        tw, th = canvas.text_size(self.words, px)
        row_h = max(icon, th)
        content_w = icon + gap + tw
        card_w = min(max_w, max(content_w + 2 * padx, canvas.px(340)))
        card_h = pady + row_h + bar_gap + bar_h + canvas.px(8) + pady
        x0 = (ax0 + ax1 - card_w) / 2.0
        y0 = ay1 - canvas.px(18) - card_h

        fill = style.SUCCESS if self.aligned else style.ROLE_SURFACE
        ink = style.ROLE_TEXT_ON_ACCENT if self.aligned else style.ROLE_TEXT
        canvas.round_rect(x0, y0, x0 + card_w, y0 + card_h, canvas.px(20), fill)

        # Top row: crisp arrow/tick + concise words, centred in the card
        rx = x0 + (card_w - content_w) / 2.0
        rym = y0 + pady + row_h / 2.0
        if self.aligned:
            _tick(canvas, rx + icon / 2.0, rym, icon * 0.78, ink)
            canvas.text(self.words, rx + icon + gap, rym - th / 2.0, px, ink)
        elif self.direction == "left":
            canvas.arrow("<", rx, rym, icon, ink)
            canvas.text(self.words, rx + icon + gap, rym - th / 2.0, px, ink)
        else:
            canvas.text(self.words, rx, rym - th / 2.0, px, ink)
            canvas.arrow(">", rx + tw + gap, rym, icon, ink)

        # Bottom row: horizontal alignment track with green target zone + live arm marker
        tx0 = x0 + padx
        tx1 = x0 + card_w - padx
        ty = y0 + pady + row_h + bar_gap + bar_h / 2.0
        r_bar = max(2, int(bar_h // 2))
        track_col = style.ROLE_SURFACE if self.aligned else style.ROLE_PROGRESS_TRACK
        canvas.round_rect(tx0, ty - bar_h / 2.0, tx1, ty + bar_h / 2.0, r_bar, track_col)

        span = max(float(self.span_m), 1e-3)
        tw_frac = min(0.45, max(0.06, float(self.tol_m) / (2.0 * span)))
        mid = 0.5 * (tx0 + tx1)
        half_zone = (tx1 - tx0) * tw_frac
        zone_col = style.ROLE_TEXT_ON_ACCENT if self.aligned else style.SUCCESS
        canvas.round_rect(
            mid - half_zone,
            ty - bar_h / 2.0,
            mid + half_zone,
            ty + bar_h / 2.0,
            r_bar,
            zone_col,
        )
        # Subtle center tick
        cv2.line(
            canvas.img,
            (int(round(mid)), int(round(ty - bar_h * 0.75))),
            (int(round(mid)), int(round(ty + bar_h * 0.75))),
            canvas.c(ink),
            max(2, canvas.px(2)),
            cv2.LINE_AA,
        )
        # Arm position dot: offset_m < 0 -> left of center (steer right -> glides rightward)
        frac = 0.5 + float(np.clip(self.offset_m / (2.0 * span), -0.5, 0.5))
        xd = tx0 + (tx1 - tx0) * frac
        dot_r = canvas.px(11)
        dot_col = style.ROLE_TEXT if self.aligned else style.ROLE_SELECTED
        cv2.circle(
            canvas.img,
            (int(round(xd)), int(round(ty))),
            dot_r,
            canvas.c(dot_col),
            -1,
            cv2.LINE_AA,
        )
        cv2.circle(
            canvas.img,
            (int(round(xd)), int(round(ty))),
            dot_r,
            canvas.c(style.ROLE_TEXT_ON_ACCENT),
            max(1, canvas.px(2)),
            cv2.LINE_AA,
        )


@dataclass(frozen=True)
class LateralAlignGuide:
    """One moment of the drive-up lateral alignment guide (compatible with ShelfFeed.set_guide)."""

    offset_m: float
    tol_m: float
    aligned: bool
    direction: str  # "left", "right", or ""
    cm: int
    dist_m: float | None = None
    title: str = "Fridge"

    @property
    def panel_text(self) -> str:
        dist = "" if self.dist_m is None else f" ({self.dist_m:.2f} m)"
        if self.aligned:
            return f"Aligned{dist}"
        side = "Left" if self.direction == "left" else "Right"
        return f"{side} {max(1, self.cm)} cm{dist}"

    def apply(self, overlay: Overlay | None = None) -> Overlay:
        ov = overlay or Overlay()
        cue = LateralAlignCue(
            offset_m=self.offset_m,
            tol_m=self.tol_m,
            aligned=self.aligned,
            direction=self.direction,
            cm=self.cm,
        )
        return replace(
            ov,
            title=self.title or ov.title,
            message="",
            layers=ov.layers + (cue,),
        )


class LateralTracker:
    """Sticky drive-up lateral alignment state (hysteresis + whole-cm rounding, zero flicker)."""

    def __init__(
        self,
        target_m: float = 0.0,
        tol_m: float = ALIGN_TOL_M,
        exit_factor: float = ALIGN_EXIT_FACTOR,
    ) -> None:
        self.target_m = float(target_m)
        self.tol_m = max(0.01, float(tol_m))
        self.exit_factor = max(1.0, float(exit_factor))
        self._aligned = False
        self._cm = _StickyCm()

    def update(
        self, lat_m: float, dist_m: float | None = None, title: str = "Fridge"
    ) -> LateralAlignGuide:
        offset_m = float(lat_m) - self.target_m
        err = abs(offset_m)
        if self._aligned:
            if err > self.tol_m * self.exit_factor:
                self._aligned = False
        elif err <= self.tol_m:
            self._aligned = True
        direction = "" if self._aligned else ("left" if offset_m > 0.0 else "right")
        return LateralAlignGuide(
            offset_m=offset_m,
            tol_m=self.tol_m,
            aligned=self._aligned,
            direction=direction,
            cm=self._cm(err),
            dist_m=dist_m,
            title=title,
        )
