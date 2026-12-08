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
_SCAN = (26, 156, 192)  # series cyan: the scan line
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
    d = _Draw(img, bgr)
    if overlay.scanning is not None:
        y = int(round((overlay.scanning % 1.0) * (h - 1)))
        cv2.line(img, (0, y), (w - 1, y), d.c(_SCAN), d.px(3))
    title = d.title_size(overlay.title) if overlay.title else (0, 0)
    for box in sorted(overlay.boxes, key=lambda b: b.selected):  # the selected one on top
        d.box(to_full(box.xyxy), box.label, box.selected, keep_out=title)
    top = d.title(overlay.title) if overlay.title else 0
    bottom = d.hints(overlay.hints) if overlay.hints else 0
    lines = [_SCANNING_TEXT] if overlay.scanning is not None else []
    if overlay.message:
        lines += d.wrap(overlay.message)
    if lines:
        d.banner(lines)
    if overlay.countdown is not None:
        d.countdown(*overlay.countdown, top=top, bottom=bottom)
    return img


def _identity(xyxy):
    return xyxy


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

    def __init__(self, img, bgr):
        self.img = img
        self.h, self.w = img.shape[:2]
        self.s = self.h / 480.0
        self.bgr = bgr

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
        x0, x1 = sorted((xyxy[0], xyxy[2]))
        y0, y1 = sorted((xyxy[1], xyxy[3]))
        if x1 < 0 or y1 < 0 or x0 > self.w - 1 or y0 > self.h - 1:
            return
        x0, x1 = (int(round(min(max(v, 0), self.w - 1))) for v in (x0, x1))
        y0, y1 = (int(round(min(max(v, 0), self.h - 1))) for v in (y0, y1))
        colour, ink, line, scale = (
            (_ACCENT, _ON_ACCENT, self.px(5), 1.0) if selected else (_ITEM, _INK, self.px(2), 0.75)
        )
        cv2.rectangle(self.img, (x0, y0), (x1, y1), self.c(colour), line)
        if not label:
            return
        tw, th, base = self.text_size(label, scale)
        pad = self.px(6)
        tag_w, tag_h = tw + 2 * pad, th + base + 2 * pad
        tx = min(max(x0 - line // 2, 0), max(self.w - tag_w, 0))
        ty = y0 - line // 2 - tag_h  # above the box ...
        if ty < 0 or (tx < keep_out[0] and ty < keep_out[1]):
            ty = y0 + line // 2 + 1  # ... or just inside its top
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

    def hints(self, hints, scale=0.8) -> int:
        """Draws the hints strip along the bottom; its height. A lone <, >, ^ or v in a hint is
        drawn as a solid arrow (Hershey's ^ is a small caret)."""
        _, th, base = self.text_size("Xg", scale)
        py = self.px(10)
        bh = th + base + 2 * py
        self.bar(0, self.h - bh, self.w, self.h)
        cell = self.w / len(hints)
        y_base = self.h - bh + py + th
        for i, text in enumerate(hints):
            tokens = [(t, self._token_width(t, scale)) for t in text.split()]
            gap = self.text_size(" ", scale)[0]
            width = sum(tw for _, tw in tokens) + gap * (len(tokens) - 1)
            x = cell * i + (cell - width) / 2
            for t, tw in tokens:
                if t in _ARROWS:
                    self._arrow(t, int(x), y_base, tw)
                else:
                    self.put(t, x, y_base, scale, _INK)
                x += tw + gap
        return bh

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
