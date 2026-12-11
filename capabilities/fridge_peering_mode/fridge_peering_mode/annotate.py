"""Shelf view's drawing on the wrist feed: what the user sees on the touchscreen.

render() takes a wrist colour image and an Overlay (every item's box with its class, the selected
item, the row title, joystick hints, a message, the exit countdown, the scanning animation, a
digital pan) and returns a NEW frame of a given aspect (RammpUI shows the feed in a square panel
and crops whatever does not fit: ui_overlay_aspect 1.0), never modifying its input:

    title band   slate, the row ("Row 1 of 2") or "Scanning the fridge", white
    image area   the wrist image (the pan's crop widened to the area's shape where the image
                 allows, the rest letterboxed), the items' boxes with rounded label pills (the
                 selected one yellow with dark text, the others blue with white text), the
                 golden scanning line, a message pill
    info band    slate: the joystick hints (shrunk to fit, every hint whole), or the exit
                 countdown (the band fills yellow from the left, "Hold > to exit"), or the
                 message when there are no hints

Styled after RammpUI (colours sampled from the live UI, a rounded sans: the bundled Quicksand Bold,
OFL, else DejaVu Sans Bold). Text is drawn with PIL once per (string, size) and cached; arrows are
polygons (Quicksand has none). Pure numpy + cv2 + PIL: no ROS. Sizes scale with the frame's height
(720 px nominal; RammpUI shows it about 1000 px tall).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

# RammpUI tokens, RGB (sampled from the live UI, 2026-12-08)
_BAND = (0x49, 0x54, 0x6E)  # panel slate: both bands
_LETTERBOX = (0x2E, 0x34, 0x45)  # around the image where it does not fill its area
_BLUE = (0x4B, 0x6A, 0xB3)  # primary button: every item but the selected one
_YELLOW = (0xF4, 0xB2, 0x31)  # the accent: the selected item, the countdown's fill
_DARK = (0x30, 0x37, 0x48)  # text on yellow
_WHITE = (255, 255, 255)
_SCAN_GOLD = (255, 194, 61)  # #FFC23D: the scanning line's core (Alex's spec: golden, glowing)
_SIDES = ("left", "right", "up", "down")
_ARROWS = ("<", ">", "^", "v")
_SCANNING_TEXT = "Scanning the fridge"
_FONTS = (
    Path(__file__).resolve().parent / "fonts" / "Quicksand-Bold.ttf",
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
)
NOMINAL_H = 720.0  # sizes below are for a 720 px tall frame


@dataclass(frozen=True)
class Box:
    xyxy: tuple[float, float, float, float]  # full source image pixels; may extend past its edges
    label: str  # the item's class, e.g. "cup"
    selected: bool = False


@dataclass(frozen=True)
class Overlay:
    boxes: tuple[Box, ...] = ()
    title: str = ""  # the title band, e.g. "Row 1 of 2"
    hints: tuple[str, ...] = ()  # the info band, e.g. ("< > item", "^ v row", "hold to exit")
    message: str = ""  # a pill on the image (in the info band when there are no hints)
    countdown: tuple[str, float] | None = None  # (side, fraction elapsed): the info band fills
    scanning: float | None = None  # animation phase in [0, 1): scan line + "Scanning the fridge"
    crop: tuple[int, int, int, int] | None = None  # digital pan (x0, y0, x1, y1) of the source


def row_title(index: int, count: int) -> str:
    """'Row 1 of 2' for the first of two rows (index from 0)."""
    return f"Row {index + 1} of {count}"


def frame_size(src_h: int, src_w: int, aspect=None, height=None) -> tuple[int, int]:
    """(height, width) of the frame render() makes: `height` (default the source's) by
    height x aspect (default the source's aspect)."""
    h = int(height or src_h)
    w = int(round(h * float(aspect))) if aspect else int(round(h * src_w / float(src_h)))
    return h, max(w, 1)


def render(
    image: np.ndarray, overlay: Overlay, *, bgr: bool, aspect=None, height=None
) -> np.ndarray:
    """A new frame_size() x 3 uint8 frame: the bands, `image` in the area between them (cropped
    by overlay.crop) and the overlay drawn. `bgr`: the channel order of `image` (and of the
    frame). A grey (2-D) image comes back as 3 channels."""
    src = _three_channel(image)
    sh, sw = src.shape[:2]
    H, W = frame_size(sh, sw, aspect, height)
    d = _Draw(np.empty((H, W, 3), np.uint8), bgr)
    tb = d.px(78)
    bb = d.px(78)
    area = (0, tb, W, H - bb)
    to_frame = d.image(src, overlay.crop, area)
    if overlay.scanning is not None:
        d.scan_line(overlay.scanning % 1.0, area)
    for box in sorted(overlay.boxes, key=lambda b: b.selected):  # the selected one on top
        d.box(to_frame(box.xyxy), box.label, box.selected, area)
    title = overlay.title or (_SCANNING_TEXT if overlay.scanning is not None else "")
    d.band(0, tb)
    if title:
        d.text_line(title, d.px(28), tb, d.px(40), _WHITE)
    d.band(H - bb, H)
    if overlay.countdown is not None:
        d.countdown(*overlay.countdown, H - bb, H)
    elif overlay.hints:
        d.hints(overlay.hints, H - bb, H)
    elif overlay.message:
        d.centred(overlay.message, H - bb, H)
    if overlay.message and (overlay.hints or overlay.countdown is not None):
        d.message_pill(overlay.message, area)
    return d.img


def _three_channel(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[..., 0]
    if image.ndim == 2:
        return cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_GRAY2RGB)
    return image[..., :3]


def fit_region(crop, src_w: int, src_h: int, area_w: int, area_h: int):
    """The source region (x0, y0, x1, y1) shown in an area_w x area_h area for `crop` (None: the
    whole image): the crop widened (or heightened) about its centre to the area's shape as far
    as the image allows, kept inside it. Whatever still differs in shape is letterboxed."""
    x0, y0, x1, y1 = (0.0, 0.0, float(src_w), float(src_h)) if crop is None else map(float, crop)
    x0, x1 = max(0.0, min(x0, x1)), min(float(src_w), max(x0, x1))
    y0, y1 = max(0.0, min(y0, y1)), min(float(src_h), max(y0, y1))
    cw, ch = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    a = area_w / float(area_h)
    if cw / ch > a:
        ch = min(cw / a, float(src_h))
    else:
        cw = min(ch * a, float(src_w))
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rx0 = min(max(cx - cw / 2.0, 0.0), src_w - cw)
    ry0 = min(max(cy - ch / 2.0, 0.0), src_h - ch)
    return rx0, ry0, rx0 + cw, ry0 + ch


# ------------------------------------------------------------------ text (PIL, cached)


@lru_cache(maxsize=16)
def _font(px: int):
    from PIL import ImageFont

    for path in _FONTS:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), px)
            except OSError:
                continue
    return ImageFont.load_default()


@lru_cache(maxsize=1024)
def text_alpha(text: str, px: int) -> np.ndarray:
    """The text's coverage (uint8, h x w): one line, height the font's ascent + descent."""
    from PIL import Image, ImageDraw

    font = _font(px)
    x0, _, x1, _ = font.getbbox(text)
    try:
        ascent, descent = font.getmetrics()
    except AttributeError:  # the bitmap fallback
        ascent, descent = px, 0
    img = Image.new("L", (max(1, x1 - x0), max(1, ascent + descent)), 0)
    ImageDraw.Draw(img).text((-x0, 0), text, font=font, fill=255)
    out = np.asarray(img, dtype=np.uint8)
    out.setflags(write=False)
    return out


def font_name() -> str:
    """The font the text is drawn in (for the log)."""
    return next((p.name for p in _FONTS if p.is_file()), "PIL's default bitmap font")


_SPRITES = {}  # (h, w, bgr) -> (the scan line's glow, rows above its core)


def _scan_sprite(h: int, w: int, bgr: bool):
    """The scanning line's light, made once per area size: a golden core with a soft bloom below
    it and a longer fading trail above it (it sweeps down), as uint8 light to add on."""
    key = (h, w, bgr)
    if key not in _SPRITES:
        s = h / 480.0
        trail, below, core = max(4, int(90 * s)), max(2, int(16 * s)), max(1, int(1.5 * s))
        dy = np.arange(-trail, below + 1, dtype=np.float32)
        a = np.where(
            dy < 0,
            0.10 * np.exp(dy / (trail / 2.5)) + 0.45 * np.exp(dy / (5.0 * s + 1.0)),
            0.55 * np.exp(-dy / (4.0 * s + 1.0)),
        )
        a[np.abs(dy) <= core] = 1.0
        rgb = np.array(_SCAN_GOLD[::-1] if bgr else _SCAN_GOLD, np.float32)
        col = np.clip(a[:, None] * rgb[None, :], 0, 255).astype(np.uint8)
        sprite = np.ascontiguousarray(np.broadcast_to(col[:, None, :], (len(a), w, 3)))
        _SPRITES[key] = (sprite, trail)
    return _SPRITES[key]


class _Draw:
    """Drawing on one frame, sizes scaled from 720 px tall."""

    def __init__(self, img, bgr):
        self.img = img
        self.h, self.w = img.shape[:2]
        self.s = self.h / NOMINAL_H
        self.bgr = bgr

    def c(self, rgb):
        return tuple(rgb[::-1]) if self.bgr else tuple(rgb)

    def px(self, v) -> int:
        return max(1, int(round(v * self.s)))

    # ---------------------------------------------------------------- shapes

    def fill(self, x0, y0, x1, y1, rgb):
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1, y1 = min(int(x1), self.w), min(int(y1), self.h)
        if x1 > x0 and y1 > y0:  # cv2: ~10x faster than numpy broadcasting a colour tuple
            cv2.rectangle(self.img, (x0, y0), (x1 - 1, y1 - 1), self.c(rgb), -1)

    def band(self, y0, y1):
        self.fill(0, y0, self.w, y1, _BAND)

    def round_rect(self, x0, y0, x1, y1, r, rgb, thickness=-1):
        """A rectangle with rounded corners (radius r), filled (thickness -1) or outlined."""
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        r = int(max(0, min(r, (x1 - x0) // 2, (y1 - y0) // 2)))
        c = self.c(rgb)
        if thickness < 0:
            cv2.rectangle(self.img, (x0 + r, y0), (x1 - r, y1), c, -1)
            cv2.rectangle(self.img, (x0, y0 + r), (x1, y1 - r), c, -1)
            for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
                cv2.circle(self.img, (cx, cy), r, c, -1, cv2.LINE_AA)
            return
        t = int(thickness)
        cv2.line(self.img, (x0 + r, y0), (x1 - r, y0), c, t, cv2.LINE_AA)
        cv2.line(self.img, (x0 + r, y1), (x1 - r, y1), c, t, cv2.LINE_AA)
        cv2.line(self.img, (x0, y0 + r), (x0, y1 - r), c, t, cv2.LINE_AA)
        cv2.line(self.img, (x1, y0 + r), (x1, y1 - r), c, t, cv2.LINE_AA)
        for (cx, cy), a0 in (
            ((x0 + r, y0 + r), 180),
            ((x1 - r, y0 + r), 270),
            ((x1 - r, y1 - r), 0),
            ((x0 + r, y1 - r), 90),
        ):
            cv2.ellipse(self.img, (cx, cy), (r, r), 0, a0, a0 + 90, c, t, cv2.LINE_AA)

    # ---------------------------------------------------------------- text

    def blit(self, alpha, x, y, rgb, split=None, rgb2=None):
        """Text coverage `alpha` at (x, y) top-left in colour rgb (left of column `split`: rgb2
        when given), clipped to the frame."""
        h, w = alpha.shape
        x, y = int(round(x)), int(round(y))
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, self.w), min(y + h, self.h)
        if x1 <= x0 or y1 <= y0:
            return
        a = alpha[y0 - y : y1 - y, x0 - x : x1 - x].astype(np.float32)[..., None] * (1 / 255.0)
        roi = self.img[y0:y1, x0:x1]
        col = np.empty((1, x1 - x0, 3), np.float32)
        col[:] = self.c(rgb)
        if split is not None and rgb2 is not None:
            k = int(min(max(split - x0, 0), x1 - x0))
            col[:, :k] = self.c(rgb2)
        roi[:] = (roi * (1.0 - a) + col * a).astype(np.uint8)

    def text_size(self, text, px):
        a = text_alpha(text, int(px))
        return a.shape[1], a.shape[0]

    def text_line(self, text, x, band_h, px, rgb, y0=0):
        """`text` left at x, centred vertically in the band from y0, band_h tall."""
        a = text_alpha(text, int(px))
        self.blit(a, x, y0 + (band_h - a.shape[0]) / 2.0, rgb)

    def centred(self, text, y0, y1, px=40):
        """`text` centred in the band [y0, y1), shrunk to fit its width."""
        px = self.px(px)
        while px > 8 and self.text_size(text, px)[0] > self.w - 2 * self.px(24):
            px = int(px * 0.9)
        w, h = self.text_size(text, px)
        self.blit(text_alpha(text, px), (self.w - w) / 2.0, y0 + (y1 - y0 - h) / 2.0, _WHITE)

    # ---------------------------------------------------------------- the image

    def image(self, src, crop, area):
        """The source (its crop widened to the area's shape) scaled into `area`, letterboxed;
        returns the map from source pixels into the frame."""
        ax0, ay0, ax1, ay1 = area
        aw, ah = ax1 - ax0, ay1 - ay0
        sh, sw = src.shape[:2]
        rx0, ry0, rx1, ry1 = fit_region(crop, sw, sh, aw, ah)
        s = min(aw / (rx1 - rx0), ah / (ry1 - ry0))
        dw, dh = max(1, int(round((rx1 - rx0) * s))), max(1, int(round((ry1 - ry0) * s)))
        ox, oy = ax0 + (aw - dw) // 2, ay0 + (ah - dh) // 2
        self.fill(ax0, ay0, ax1, ay1, _LETTERBOX)
        part = src[
            int(ry0) : max(int(ry0) + 1, int(round(ry1))),
            int(rx0) : max(int(rx0) + 1, int(round(rx1))),
        ]
        interp = cv2.INTER_LINEAR if s >= 1.0 else cv2.INTER_AREA
        self.img[oy : oy + dh, ox : ox + dw] = cv2.resize(part, (dw, dh), interpolation=interp)

        def to_frame(xyxy):
            a, b, c, e = xyxy
            return (ox + (a - rx0) * s, oy + (b - ry0) * s, ox + (c - rx0) * s, oy + (e - ry0) * s)

        self.shown = (ox, oy, ox + dw, oy + dh)
        return to_frame

    def scan_line(self, phase, area):
        """The golden line at `phase` down the shown image, its light added (saturating) onto
        only the rows it covers."""
        x0, y0, x1, y1 = self.shown if hasattr(self, "shown") else area
        h, w = y1 - y0, x1 - x0
        sprite, trail = _scan_sprite(h, w, self.bgr)
        top = int(round(phase * (h - 1))) - trail
        a, b = max(top, 0), min(top + sprite.shape[0], h)
        if b > a:
            roi = self.img[y0 + a : y0 + b, x0:x1]
            self.img[y0 + a : y0 + b, x0:x1] = cv2.add(roi, sprite[a - top : b - top])

    def box(self, xyxy, label, selected, area):
        """One item's rounded box and its label pill (above the box, or inside its top when there
        is no room), both kept inside the shown image."""
        ax0, ay0, ax1, ay1 = self.shown if hasattr(self, "shown") else area
        x0, x1 = sorted((xyxy[0], xyxy[2]))
        y0, y1 = sorted((xyxy[1], xyxy[3]))
        if x1 < ax0 or y1 < ay0 or x0 > ax1 - 1 or y0 > ay1 - 1:
            return
        t = self.px(6 if selected else 4)
        e = t // 2 + 1  # the outline's half width: it stays inside the image too
        x0, x1 = (min(max(v, ax0 + e), ax1 - 1 - e) for v in (x0, x1))
        y0, y1 = (min(max(v, ay0 + e), ay1 - 1 - e) for v in (y0, y1))
        colour = _YELLOW if selected else _BLUE
        ink = _DARK if selected else _WHITE
        self.round_rect(x0, y0, x1, y1, self.px(10), colour, t)
        if not label:
            return
        px = self.px(32 if selected else 28)
        tw, th = self.text_size(label, px)
        padx, pady = self.px(14), self.px(5)
        pw, ph = tw + 2 * padx, th + 2 * pady
        tx = min(max(x0 - t / 2, ax0), max(ax1 - pw, ax0))
        ty = y0 - t / 2 - ph - self.px(4)  # above the box ...
        if ty < ay0:
            ty = y0 + t  # ... or just inside its top
        ty = min(ty, max(ay1 - ph, ay0))
        self.round_rect(tx, ty, tx + pw, ty + ph, ph // 2, colour)
        self.blit(text_alpha(label, px), tx + padx, ty + pady, ink)

    def message_pill(self, text, area):
        x0, y0, x1, _ = self.shown if hasattr(self, "shown") else area
        px = self.px(32)
        while px > 8 and self.text_size(text, px)[0] > (x1 - x0) - 2 * self.px(40):
            px = int(px * 0.9)
        tw, th = self.text_size(text, px)
        padx, pady = self.px(22), self.px(10)
        pw, ph = tw + 2 * padx, th + 2 * pady
        px0, py0 = (x0 + x1 - pw) / 2.0, y0 + self.px(16)
        self.round_rect(px0, py0, px0 + pw, py0 + ph, ph // 2, _BAND)
        self.blit(text_alpha(text, px), px0 + padx, py0 + pady, _WHITE)

    # ---------------------------------------------------------------- the info band

    def _token_width(self, token, px) -> int:
        if token in _ARROWS:
            return int(px * 0.62)
        return self.text_size(token, px)[0]

    def _hint_width(self, text, px) -> int:
        tokens = text.split()
        gap = int(px * 0.3)
        return sum(self._token_width(t, px) for t in tokens) + gap * (len(tokens) - 1)

    def _arrow(self, token, x, y_mid, a, rgb):
        top, bot, mid_x = y_mid - a // 2, y_mid + a // 2, x + a // 2
        pts = {
            "<": [(x, y_mid), (x + a, top), (x + a, bot)],
            ">": [(x + a, y_mid), (x, top), (x, bot)],
            "^": [(mid_x, top), (x, bot), (x + a, bot)],
            "v": [(mid_x, bot), (x, top), (x + a, top)],
        }[token]
        cv2.fillConvexPoly(self.img, np.array(pts, np.int32), self.c(rgb), cv2.LINE_AA)

    def _hint(self, text, x, y0, y1, px, rgb=_WHITE, split=None, rgb2=None):
        gap = int(px * 0.3)
        y_mid = (y0 + y1) // 2
        for t in text.split():
            tw = self._token_width(t, px)
            if t in _ARROWS:
                a = int(px * 0.62)
                use = (
                    rgb2 if (split is not None and rgb2 is not None and x + a / 2 < split) else rgb
                )
                self._arrow(t, int(x), y_mid, a, use)
            else:
                alpha = text_alpha(t, px)
                self.blit(alpha, x, y_mid - alpha.shape[0] / 2.0, rgb, split, rgb2)
            x += tw + gap
        return x

    def hints(self, hints, y0, y1, px=34):
        """The hints across the band, every one whole: shrunk until they fit, the space shared
        out evenly."""
        px = self.px(px)
        margin = self.px(16)
        while px > 8:
            widths = [self._hint_width(t, px) for t in hints]
            if sum(widths) + margin * (len(hints) + 1) <= self.w:
                break
            px = int(px * 0.92)
        widths = [self._hint_width(t, px) for t in hints]
        space = max(self.w - sum(widths), 0) / (len(hints) + 1)
        x = space
        for text, w in zip(hints, widths, strict=True):
            self._hint(text, x, y0, y1, px)
            x += w + space

    def countdown(self, side, fraction, y0, y1, px=36):
        """The exit countdown: the band fills yellow from the left by `fraction`; "Hold <arrow>
        to exit" in the middle, dark where on yellow. The same for every side."""
        if side not in _SIDES:
            raise ValueError(f"countdown side {side!r}: not one of {_SIDES}")
        f = min(max(float(fraction), 0.0), 1.0)
        split = int(round(self.w * f))
        if split > 0:
            self.fill(0, y0, split, y1, _YELLOW)
        text = f"Hold {_ARROWS[_SIDES.index(side)]} to exit"
        px = self.px(px)
        w = self._hint_width(text, px)
        self._hint(text, (self.w - w) / 2.0, y0, y1, px, _WHITE, split, _DARK)
