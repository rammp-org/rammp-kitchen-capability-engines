"""Shelf view's drawing on the wrist feed: what the user sees on the touchscreen.

render() takes a wrist colour image and an Overlay (every item's box with its class, the selected
item, the row title, joystick hints, a message, the exit countdown, the scanning animation, a
digital pan) and returns a new image with it all drawn. Pure numpy + cv2: no ROS, never modifies
its input.

The user sits about 60 cm from the screen: big text, few words, flat dark bars, one accent colour
(the selected item). Colours are alex-style's dark tokens, defined once in RGB and swapped for a
BGR image. Every size scales with the image height, so 480p and 720p look alike.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# alex-style dark tokens, RGB
_INK = (228, 225, 216)
_PANEL = (20, 21, 22)
_ACCENT = (226, 104, 60)  # the selected item only
_ON_ACCENT = (14, 15, 16)
_ITEM = (47, 98, 232)  # series blue: every other item
_EXIT = (224, 58, 47)  # series red: the exit ring's fill
_TRACK = (90, 92, 94)  # status off: the exit ring's track
_SCAN_GOLD = (255, 194, 61)  # #FFC23D: the scanning line's core (Alex's spec: golden, glowing)
_BAR_ALPHA = 0.8
_FONT = cv2.FONT_HERSHEY_DUPLEX
_SIDES = ("left", "right", "up", "down")
_ARROWS = ("<", ">", "^", "v")
_SCANNING_TEXT = "Scanning the fridge"
_EXIT_TEXT = "Exit"


@dataclass(frozen=True)
class Box:
    xyxy: tuple[float, float, float, float]  # full source image pixels; may extend past its edges
    label: str  # the item's class, e.g. "cup"
    selected: bool = False


@dataclass(frozen=True)
class Overlay:
    boxes: tuple[Box, ...] = ()
    title: str = ""  # top-left, e.g. "Row 1 of 2"
    hints: tuple[str, ...] = ()  # the bottom strip, e.g. ("< > item", "^ v row", "hold to exit")
    message: str = ""  # a centred banner, wrapped to the image width
    countdown: tuple[str, float] | None = None  # (side, fraction elapsed): the exit ring
    scanning: float | None = None  # animation phase in [0, 1): scan line + "Scanning the fridge"
    crop: tuple[int, int, int, int] | None = None  # digital pan (x0, y0, x1, y1) of the source


def row_title(index: int, count: int) -> str:
    """'Row 1 of 2' for the first of two rows (index from 0)."""
    return f"Row {index + 1} of {count}"


def render(image: np.ndarray, overlay: Overlay, *, bgr: bool) -> np.ndarray:
    """A new HxWx3 uint8 image: `image` (cropped and rescaled when overlay.crop is set) with the
    overlay drawn. `bgr` is the channel order of `image`. A grey (2-D) image comes back as 3
    channels. An empty Overlay returns an unchanged copy."""
    img = _three_channel(image)
    h, w = img.shape[:2]
    to_full = _identity
    if overlay.crop is not None:
        img, to_full = _crop(img, overlay.crop)
    area = (0, 0, w, h)
    if overlay.hints:  # the info frame: fixed bands, the (cropped) image between them
        img, to_full, area = _framed(img, to_full, overlay, bgr)
    d = _Draw(img, bgr, area)
    if overlay.scanning is not None:
        scan_glow(img, (overlay.scanning % 1.0) * (h - 1), bgr)
    title = d.title_size(overlay.title) if overlay.title else (0, 0)
    if overlay.hints:
        title = (0, 0)  # the title has its own band
    for box in sorted(overlay.boxes, key=lambda b: b.selected):  # the selected one on top
        d.box(to_full(box.xyxy), box.label, box.selected, keep_out=title)
    top = d.title(overlay.title) if overlay.title else 0
    in_band = bool(overlay.hints) and overlay.countdown is not None
    if in_band:  # the exit countdown fills the info band: never cropped, any direction
        bottom = d.exit_band(*overlay.countdown)
    else:
        bottom = d.hints(overlay.hints) if overlay.hints else 0
    lines = [_SCANNING_TEXT] if overlay.scanning is not None else []
    if overlay.message:
        lines += d.wrap(overlay.message)
    if lines:
        d.banner(lines)
    if overlay.countdown is not None and not in_band:
        d.countdown(*overlay.countdown, top=top, bottom=bottom)
    return img


def _identity(xyxy):
    return xyxy


_SPRITES = {}  # (h, w, bgr) -> (the scan line's glow, rows above its core)


def _scan_sprite(h: int, w: int, bgr: bool):
    """The scanning line's light, made once per image size: a golden core (2 px at 480p) with a
    soft bloom below it and a longer fading trail above it (it sweeps down), as uint8 light to
    add onto the image."""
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
        col = np.clip(a[:, None] * rgb[None, :], 0, 255).astype(np.uint8)  # rows x 3
        _SPRITES[key] = (
            np.ascontiguousarray(np.broadcast_to(col[:, None, :], (len(a), w, 3))),
            trail,
        )
    return _SPRITES[key]


def scan_glow(img: np.ndarray, y: float, bgr: bool) -> None:
    """The scanning line at row y, in place: its light added (saturating) onto the rows it
    covers only, no full-image work per frame."""
    h, w = img.shape[:2]
    sprite, trail = _scan_sprite(h, w, bgr)
    top = int(round(y)) - trail
    a, b = max(top, 0), min(top + sprite.shape[0], h)
    if b > a:
        roi = img[a:b]
        cv2.add(roi, sprite[a - top : b - top], dst=roi)


def _framed(img, to_full, overlay, bgr):
    """The info frame: a title band on top (when there is a title) and the hints band at the
    bottom, never over the image; the image scaled (aspect kept) into the area between them,
    centred, the sides dark. (the new image, the box map into it, that area x0, y0, x1, y1)."""
    h, w = img.shape[:2]
    d = _Draw(img, bgr)
    top = d.title_size(overlay.title)[1] if overlay.title else 0
    bottom = d.hints_height()
    ah = max(1, h - top - bottom)
    s = ah / float(h)
    aw = max(1, int(round(w * s)))
    x0 = (w - aw) // 2
    out = np.empty_like(img)
    out[:] = d.c(_PANEL)
    out[top : top + ah, x0 : x0 + aw] = cv2.resize(img, (aw, ah), interpolation=cv2.INTER_AREA)

    def mapped(xyxy):
        a, b, c, e = to_full(xyxy)
        return (x0 + a * s, top + b * s, x0 + c * s, top + e * s)

    return out, mapped, (x0, top, x0 + aw, top + ah)


def _three_channel(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] == 1:
        image = image[..., 0]
    if image.ndim == 2:
        return cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_GRAY2RGB)
    return np.ascontiguousarray(image[..., :3]).copy()


def _crop(img, crop):
    """(the crop of `img` scaled back to its size, a map from source pixels into it). A crop of
    another aspect ratio than the image is stretched: the caller picks a matching one."""
    h, w = img.shape[:2]
    x0 = min(max(int(crop[0]), 0), w - 1)
    y0 = min(max(int(crop[1]), 0), h - 1)
    x1 = min(max(int(crop[2]), x0 + 1), w)
    y1 = min(max(int(crop[3]), y0 + 1), h)
    sx, sy = w / (x1 - x0), h / (y1 - y0)
    out = cv2.resize(img[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_LINEAR)

    def to_full(xyxy):
        a, b, c, e = xyxy
        return ((a - x0) * sx, (b - y0) * sy, (c - x0) * sx, (e - y0) * sy)

    return out, to_full


class _Draw:
    """Drawing on one image, sizes scaled from 480p."""

    def __init__(self, img, bgr, area=None):
        self.img = img
        self.h, self.w = img.shape[:2]
        self.s = self.h / 480.0
        self.bgr = bgr
        self.area = area or (0, 0, self.w, self.h)  # where the image is: boxes stay inside it

    def c(self, rgb):
        return rgb[::-1] if self.bgr else rgb

    def px(self, v) -> int:
        return max(1, int(round(v * self.s)))

    def font(self, scale):
        """(font scale, stroke thickness) for a 480p `scale`."""
        return scale * self.s, self.px(2)

    def text_size(self, text, scale):
        fs, th = self.font(scale)
        (tw, tht), base = cv2.getTextSize(text, _FONT, fs, th)
        return tw, tht, base

    def put(self, text, x, y_base, scale, rgb):
        fs, th = self.font(scale)
        cv2.putText(self.img, text, (int(x), int(y_base)), _FONT, fs, self.c(rgb), th, cv2.LINE_AA)

    def bar(self, x0, y0, x1, y1, rgb=_PANEL, alpha=_BAR_ALPHA):
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1, y1 = min(int(x1), self.w), min(int(y1), self.h)
        if x1 <= x0 or y1 <= y0:
            return
        roi = self.img[y0:y1, x0:x1]
        fill = np.empty_like(roi)
        fill[:] = self.c(rgb)
        cv2.addWeighted(roi, 1.0 - alpha, fill, alpha, 0.0, dst=roi)

    def box(self, xyxy, label, selected, keep_out=(0, 0)):
        """One item's box and its label tag; the tag goes inside the box's top rather than off
        the image or under the title bar (`keep_out`: its width and height at the top left)."""
        ax0, ay0, ax1, ay1 = self.area
        x0, x1 = sorted((xyxy[0], xyxy[2]))
        y0, y1 = sorted((xyxy[1], xyxy[3]))
        if x1 < ax0 or y1 < ay0 or x0 > ax1 - 1 or y0 > ay1 - 1:
            return
        x0, x1 = (int(round(min(max(v, ax0), ax1 - 1))) for v in (x0, x1))
        y0, y1 = (int(round(min(max(v, ay0), ay1 - 1))) for v in (y0, y1))
        colour, ink, line, scale = (
            (_ACCENT, _ON_ACCENT, self.px(5), 1.0) if selected else (_ITEM, _INK, self.px(2), 0.75)
        )
        cv2.rectangle(self.img, (x0, y0), (x1, y1), self.c(colour), line)
        if not label:
            return
        tw, th, base = self.text_size(label, scale)
        pad = self.px(6)
        tag_w, tag_h = tw + 2 * pad, th + base + 2 * pad
        tx = min(max(x0 - line // 2, ax0), max(ax1 - tag_w, ax0))
        ty = y0 - line // 2 - tag_h  # above the box ...
        if ty < ay0 or (tx < keep_out[0] and ty < keep_out[1]):
            ty = y0 + line // 2 + 1  # ... or just inside its top
        ty = min(ty, max(ay1 - tag_h, ay0))  # never below the image
        self.bar(tx, ty, tx + tag_w, ty + tag_h, colour, 1.0)
        self.put(label, tx + pad, ty + pad + th, scale, ink)

    def title_size(self, text):
        """(width, height) of the title bar."""
        tw, th, base = self.text_size(text, 1.1)
        return tw + 2 * self.px(14), th + base + 2 * self.px(10)

    def title(self, text) -> int:
        """Draws the title bar; its height."""
        bw, bh = self.title_size(text)
        th = self.text_size(text, 1.1)[1]
        self.bar(0, 0, bw, bh)
        self.put(text, self.px(14), self.px(10) + th, 1.1, _INK)
        return bh

    def hints_height(self, scale=0.8) -> int:
        _, th, base = self.text_size("Xg", scale)
        return th + base + 2 * self.px(10)

    def _hint_width(self, text, scale) -> float:
        tokens = text.split()
        gap = self.text_size(" ", scale)[0]
        return sum(self._token_width(t, scale) for t in tokens) + gap * (len(tokens) - 1)

    def hints(self, hints, scale=0.8) -> int:
        """Draws the hints strip along the bottom; its height. Every hint whole: the text is made
        smaller until they all fit the width, the space between them shared out evenly. A lone
        <, >, ^ or v in a hint is drawn as a solid arrow (Hershey's ^ is a small caret)."""
        _, th0, base0 = self.text_size("Xg", scale)
        py = self.px(10)
        bh = th0 + base0 + 2 * py
        self.bar(0, self.h - bh, self.w, self.h)
        margin = self.px(8)
        fit = scale
        for _ in range(12):
            widths = [self._hint_width(t, fit) for t in hints]
            if sum(widths) + margin * (len(hints) + 1) <= self.w or fit <= 0.3:
                break
            fit *= 0.9
        _, th, _ = self.text_size("Xg", fit)
        space = max(self.w - sum(widths), 0) / (len(hints) + 1)
        y_base = self.h - bh + py + th0 - (th0 - th) // 2
        x = space
        for text, width in zip(hints, widths, strict=True):
            self._hint(text, x, y_base, fit)
            x += width + space
        return bh

    def exit_band(self, side, fraction, scale=0.8) -> int:
        """The exit countdown in the info band (instead of the hints): the band fills red from
        the left by `fraction`, a ring at its left fills clockwise, and "Hold <arrow> to exit"
        in the middle. The same for every side. Its height."""
        if side not in _SIDES:
            raise ValueError(f"countdown side {side!r}: not one of {_SIDES}")
        f = min(max(float(fraction), 0.0), 1.0)
        bh = self.hints_height(scale)
        y0 = self.h - bh
        self.bar(0, y0, self.w, self.h)
        if f > 0:
            self.bar(0, y0, int(round(self.w * f)), self.h, _EXIT, 0.85)
        r = max(3, int(bh * 0.32))
        t = max(2, r // 3)
        cx, cy = self.px(14) + r + t, y0 + bh // 2
        cv2.circle(self.img, (cx, cy), r + t, self.c(_PANEL), -1, cv2.LINE_AA)
        cv2.circle(self.img, (cx, cy), r, self.c(_TRACK), t, cv2.LINE_AA)
        if f > 0:
            cv2.ellipse(
                self.img, (cx, cy), (r, r), 0, -90, -90 + 360.0 * f, self.c(_INK), t, cv2.LINE_AA
            )
        text = f"Hold {_ARROWS[_SIDES.index(side)]} to exit"
        _, th, _ = self.text_size("Xg", scale)
        width = self._hint_width(text, scale)
        self._hint(text, (self.w - width) / 2, y0 + self.px(10) + th, scale)
        return bh

    def _hint(self, text, x, y_base, scale) -> None:
        tokens = [(t, self._token_width(t, scale)) for t in text.split()]
        gap = self.text_size(" ", scale)[0]
        for t, tw in tokens:
            if t in _ARROWS:
                self._arrow(t, int(x), y_base, tw)
            else:
                self.put(t, x, y_base, scale, _INK)
            x += tw + gap

    def _token_width(self, token, scale) -> int:
        if token in _ARROWS:
            return self.text_size("X", scale)[1]  # a square the height of a capital
        return self.text_size(token, scale)[0]

    def _arrow(self, token, x, y_base, a):
        top, mid_y, mid_x = y_base - a, y_base - a // 2, x + a // 2
        pts = {
            "<": [(x, mid_y), (x + a, top), (x + a, y_base)],
            ">": [(x + a, mid_y), (x, top), (x, y_base)],
            "^": [(mid_x, top), (x, y_base), (x + a, y_base)],
            "v": [(mid_x, y_base), (x, top), (x + a, top)],
        }[token]
        cv2.fillConvexPoly(self.img, np.array(pts, np.int32), self.c(_INK), cv2.LINE_AA)

    def wrap(self, text, scale=1.0) -> list[str]:
        """`text` split into lines that fit the image width (a word too long stays whole)."""
        room = self.w - 2 * self.px(36)
        lines, line = [], ""
        for word in text.split():
            trial = f"{line} {word}" if line else word
            if line and self.text_size(trial, scale)[0] > room:
                lines.append(line)
                line = word
            else:
                line = trial
        return lines + [line] if line else lines

    def banner(self, lines, scale=1.0):
        sizes = [self.text_size(t, scale) for t in lines]
        th = max(s[1] for s in sizes)
        base = max(s[2] for s in sizes)
        lh = th + base + self.px(8)
        px, py = self.px(24), self.px(16)
        bw = min(max(s[0] for s in sizes) + 2 * px, self.w)
        bh = lh * len(lines) - self.px(8) + 2 * py
        x0, y0 = (self.w - bw) // 2, (self.h - bh) // 2
        self.bar(x0, y0, x0 + bw, y0 + bh)
        for i, (text, (tw, _, _)) in enumerate(zip(lines, sizes, strict=False)):
            self.put(text, (self.w - tw) / 2, y0 + py + th + i * lh, scale, _INK)

    def countdown(self, side, fraction, *, top, bottom):
        """The exit ring at the middle of `side`, filled clockwise from 12 o'clock by
        `fraction`."""
        if side not in _SIDES:
            raise ValueError(f"countdown side {side!r}: not one of {_SIDES}")
        r, t, m = self.px(40), self.px(11), self.px(16)
        reach = m + r + t
        cx, cy = {
            "left": (reach, self.h // 2),
            "right": (self.w - 1 - reach, self.h // 2),
            "up": (self.w // 2, top + reach),
            "down": (self.w // 2, self.h - 1 - bottom - reach),
        }[side]
        cv2.circle(self.img, (cx, cy), r + t, self.c(_PANEL), -1, cv2.LINE_AA)
        cv2.circle(self.img, (cx, cy), r, self.c(_TRACK), t, cv2.LINE_AA)
        f = min(max(float(fraction), 0.0), 1.0)
        if f > 0:
            sweep = 360.0 * f
            cv2.ellipse(
                self.img, (cx, cy), (r, r), 0, -90, -90 + sweep, self.c(_EXIT), t, cv2.LINE_AA
            )
        tw, th, _ = self.text_size(_EXIT_TEXT, 0.7)
        self.put(_EXIT_TEXT, cx - tw / 2, cy + th / 2, 0.7, _INK)
