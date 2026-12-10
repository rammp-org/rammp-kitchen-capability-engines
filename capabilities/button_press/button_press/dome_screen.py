"""The button choice on the user's screen: the wrist image on the engine overlay camera, framed on the five domes,
each a translucent blue disc with its name, the picked one yellow (the one yellow thing), a ripple where a tap
landed; then, while the arm presses, the chosen dome and the step in words.

Drawn with ramms_ui_tools (rammp-org/ramms-demo-ui-tools: its Feed, Overlay, frame layout and style roles), in a
worker process (its docs/performance.md: drawing in the engine's process stalls on the GIL behind the engine's busy
threads). The run's choice logic is dome_choice.py; this module is the picture and the feed's lifetime.

    DomeLayer       the discs and their labels (a frozen, picklable layer: it travels to the worker every frame)
    choose_overlay  the frame while the user chooses; pressing_overlay  the frame while the arm presses
    DomeScreen      one run's screen: the feed from the wrist camera, the wait for the choice, the press's words

Without ramms_ui_tools (an image built without it) DomeScreen draws nothing: the choice is the panel's buttons only.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from button_press import dome_choice
from button_press.dome_choice import LABELS, Chooser, Domes

try:
    from ramms_ui_tools import Overlay
    from ramms_ui_tools.boxes import LABEL_GAP, leader_line, place_labels
    from ramms_ui_tools.render import Z_LAYER
    from ramms_ui_tools.style import (
        DARK_TEXT,
        ROLE_ITEM,
        ROLE_SELECTED,
        ROLE_TEXT,
        ROLE_TEXT_ON_ACCENT,
        TEXT_LABEL,
        TEXT_LABEL_SELECTED,
    )
    from ramms_ui_tools.taps import TapRipple

    HAVE_TOOLKIT = True
except ImportError:  # the image has no ramms_ui_tools: the panel's buttons only (DomeScreen.feed is None)
    HAVE_TOOLKIT = False
    Z_LAYER = 25.0

FEED_HZ = 20.0  # the wrist camera runs at 15; the ripple wants a few more
FRAME_H = 720  # RammpUI's overlay panel is square: 720 x 720 frames
RIPPLE_S = 0.5
ITEM_ALPHA = 0.45  # a dome's blue fill: the dome still shows through
PICKED_ALPHA = 0.55
LEADER_FAR_PX = 10  # a label further than this from its disc gets a leader line (boxes.LEADER_PX)
RENDERER_WAIT_S = 10.0  # the worker is started at the run's start; the choice waits this long for it
_SHIFT = 3  # sub-pixel bits for cv2's polygons


@dataclass(frozen=True, eq=False)
class DomeLayer:
    """The domes on the feed: each disc (image px polygons) filled translucent blue (ROLE_ITEM) with a blue edge and
    a white-on-blue label; the `picked` one filled yellow (ROLE_SELECTED) with a dark-edged yellow outline and a
    dark-on-yellow label. `others` False: only the picked one (while the arm presses). Labels are placed together
    (boxes.place_labels) clear of every disc and of each other, inside the picture."""

    discs: tuple  # ((name, label, float32 (N, 2) image px), ...)
    picked: str | None = None
    others: bool = True
    z: float = Z_LAYER

    def draw(self, canvas, layout) -> None:
        shown = [(n, lab, _to_frame(layout, p)) for n, lab, p in self.discs if self.others or n == self.picked]
        for name, _, poly in shown:
            picked = name == self.picked
            got = _poly_mask(layout, poly, "fill")
            if got is not None:
                canvas.tint(
                    got[0],
                    got[1],
                    got[2],
                    ROLE_SELECTED if picked else ROLE_ITEM,
                    PICKED_ALPHA if picked else ITEM_ALPHA,
                )
            edges = ((9, DARK_TEXT), (5, ROLE_SELECTED)) if picked else ((3, ROLE_ITEM),)
            for width, rgb in edges:  # the dark edge keeps yellow readable on the cream panel
                got = _poly_mask(layout, poly, "line", canvas.px(width))
                if got is not None:
                    canvas.tint(got[0], got[1], got[2], rgb, 1.0)
        for rect, name, label in self.label_rects(canvas, layout, shown):
            picked = name == self.picked
            box = _box(next(p for n, _, p in shown if n == name))
            line = leader_line(rect, box, canvas.px(LEADER_FAR_PX))
            if line is not None:
                p, q = ((int(round(x)), int(round(y))) for x, y in line)
                rgb = ROLE_SELECTED if picked else ROLE_ITEM
                cv2.line(canvas.img, p, q, canvas.c(DARK_TEXT), canvas.px(5), cv2.LINE_AA)
                cv2.line(canvas.img, p, q, canvas.c(rgb), canvas.px(3), cv2.LINE_AA)
            px = canvas.px(TEXT_LABEL_SELECTED if picked else TEXT_LABEL)
            fill, ink = (ROLE_SELECTED, ROLE_TEXT_ON_ACCENT) if picked else (ROLE_ITEM, ROLE_TEXT)
            canvas.pill(label, rect[0], rect[1], px, fill, ink)

    def label_rects(self, canvas, layout, shown=None) -> list:
        """[(pill rect (x0, y0, x1, y1) frame px, name, label)] for the shown discs, the picked one placed first."""
        if shown is None:
            shown = [(n, lab, _to_frame(layout, p)) for n, lab, p in self.discs if self.others or n == self.picked]
        if not shown:
            return []
        order = sorted(range(len(shown)), key=lambda i: shown[i][0] != self.picked)
        anchors, sizes = [], []
        for name, label, poly in shown:
            px = canvas.px(TEXT_LABEL_SELECTED if name == self.picked else TEXT_LABEL)
            tw, th = canvas.text_size(label, px)
            anchors.append(_box(poly))
            sizes.append([(tw + 2 * canvas.px(14), th + 2 * canvas.px(5))])
        got = place_labels(
            anchors,
            sizes,
            layout.shown,
            order=order,
            gap=canvas.px(LABEL_GAP),
            scale=layout.s,
            own_blocks=[True] * len(shown),
            keep_out=anchors,  # no label on any disc: the user taps the discs
        )
        if any(g is None for g in got):  # no room clear of every disc (a very small view): as close as it goes
            got = [
                g if g is not None else alt
                for g, alt in zip(
                    got,
                    place_labels(
                        anchors,
                        sizes,
                        layout.shown,
                        order=order,
                        gap=canvas.px(LABEL_GAP),
                        scale=layout.s,
                        own_blocks=[True] * len(shown),
                    ),
                    strict=True,
                )
            ]
        return [(g[0], shown[i][0], shown[i][1]) for i, g in enumerate(got) if g is not None]


def _to_frame(layout, pts: np.ndarray) -> np.ndarray:
    sx, sy = layout.scale
    out = np.empty_like(pts, dtype=np.float32)
    out[:, 0] = layout.shown[0] + (pts[:, 0] - layout.region[0]) * sx
    out[:, 1] = layout.shown[1] + (pts[:, 1] - layout.region[1]) * sy
    return out


def _box(poly: np.ndarray) -> tuple[float, float, float, float]:
    return float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max())


def _poly_mask(layout, poly: np.ndarray, mode: str, thickness: int = 1):
    """(coverage uint8, x0, y0) of a frame-px polygon filled or outlined, cut to the shown picture; None off it."""
    pad = thickness + 2
    ax0, ay0, ax1, ay1 = layout.shown
    x0, y0 = max(int(poly[:, 0].min()) - pad, ax0), max(int(poly[:, 1].min()) - pad, ay0)
    x1, y1 = min(int(poly[:, 0].max()) + pad + 1, ax1), min(int(poly[:, 1].max()) + pad + 1, ay1)
    if x1 <= x0 or y1 <= y0:
        return None
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    p = np.round((poly - (x0, y0)) * float(1 << _SHIFT)).astype(np.int32)
    if mode == "fill":
        cv2.fillPoly(m, [p], 255, cv2.LINE_AA, _SHIFT)
    else:
        cv2.polylines(m, [p], True, 255, int(thickness), cv2.LINE_AA, _SHIFT)
    return m, x0, y0


def discs_of(domes: Domes) -> tuple:
    """The layer's discs for `domes`: computed once per measurement, not per frame."""
    return tuple((n, LABELS[n], domes.disc(n)) for n in dome_choice.NAMES)


def ripple_of(mark, now: float):
    """The tap's ripple layer (white: yellow is the pick's alone) while it lasts, else None."""
    if mark is None:
        return None
    phase = (now - mark.t) / RIPPLE_S
    if not 0.0 <= phase < 1.0:
        return None
    return TapRipple(mark.xy, phase, mark.hit, mark.in_frame)


def choose_overlay(chooser: Chooser, discs: tuple, crop, now: float):
    """The frame while the user chooses: framed on the domes, every disc labelled, the pick yellow, the ripple."""
    layers = [DomeLayer(discs, chooser.picked)]
    ripple = ripple_of(chooser.mark, now)
    if ripple is not None:
        layers.append(ripple)
    return Overlay(title=chooser.title(), message=chooser.info(), crop=crop, layers=tuple(layers))


def pressing_overlay(name: str, discs: tuple, crop, words: str):
    """The frame while the arm presses: the chosen dome alone, yellow, on the picture taken when it was chosen."""
    return Overlay(
        title=f"Pressing {LABELS[name]}", message=words, crop=crop, layers=(DomeLayer(discs, name, others=False),)
    )


class DomeScreen:
    """One run's screen for choosing the button. Make it at the start of the run (it starts the drawing worker
    then, off the run's thread), choose() at the staging pose, progress() for each step after, close() in a finally.

    `ctx`: the action's; `ui`: a capability_ui.RunUI on it; `renderer`: a holder whose get() returns the node's
    ramms_ui_tools ProcessRenderer (kept for the node's life; None: no toolkit); `log`, `warn`: str -> None."""

    def __init__(self, ctx, ui, renderer, log, warn, title):
        self.ctx, self.ui, self.title = ctx, ui, title
        self._renderer, self._log, self._warn = renderer, log, warn
        self.feed = None
        self.chooser = None
        self.chosen = None
        self.shown = False  # the overlay was opened (so it is closed again at the end)
        self._discs = self._crop = None
        self._words = ""
        self._per = None

    def choose(self, run, domes: Domes, frame, beat=None) -> str | None:
        """Wait at the staging pose for the user's choice; returns the dome's name, or None when there is no UI (the
        run presses its target). `run.per` streams the wrist camera; `frame` is the measurement's last colour image
        (on screen until the next arrives). Stop raises Cancelled; no answer in time, TimeoutError."""
        self._discs, self._crop = discs_of(domes), domes.crop()
        self._per = run.per
        overlay = all(hasattr(self.ctx, n) for n in ("publish_overlay_image", "set_overlay_visible"))
        if not overlay:  # an engine built before the overlay calls: no picture
            self._warn("button choice: this engine has no overlay camera calls: the panel's buttons only")
        self.feed = self._start_feed(frame) if overlay else None
        taps = self.feed is not None and bool(self.ui.show_overlay())
        self.shown = taps
        if self.feed is not None and not taps:
            self._warn(
                "button choice: the overlay camera can't be shown (no session, or the bridge refused): the "
                "panel's buttons only"
            )
            self._stop_feed()
        self.chooser = Chooser(domes, taps=taps)
        self.chooser.label_at = self._label_at
        if self.feed is not None:
            self.feed.set_overlay(self._choose_frame)
        try:
            self.chosen = dome_choice.wait_for_choice(
                self.ctx, self.ui, self.chooser, self.feed, title=self.title, beat=beat
            )
        except BaseException:
            self.close()
            raise
        if self.chosen is None:  # no UI session: nothing to show
            self.close()
            return None
        self._log(f"button choice: {self.chosen} ({self.chooser.how})")
        if self.feed is not None:  # keep the picture the choice was made on: the arm moves now
            per, self._per = self._per, None
            if per is not None:
                per.on("color", None)
            self.progress("Getting ready")
        return self.chosen

    def progress(self, words: str) -> None:
        """The step in words in the info band, under the chosen dome (after choose(); else nothing)."""
        if self.feed is None or self.chosen is None or words == self._words:
            return
        self._words = words
        self.feed.set_overlay(pressing_overlay(self.chosen, self._discs, self._crop, words))

    def close(self) -> None:
        """Stop the feed and hide the overlay. Safe to call twice; never raises (a picture only)."""
        self._stop_feed()
        if self.shown:
            self.shown = False
            try:
                self.ui.hide_overlay()
            except Exception as error:  # noqa: BLE001 -- the run's own outcome decides, not the overlay
                self._warn(f"button choice: hiding the overlay failed: {error!r}")

    # -- internals --------------------------------------------------------------------------------------------------

    def _label_at(self, frame_xy):
        """The dome whose label pill is under frame point `frame_xy` on the frame last published, or None. The pills
        are placed as the worker places them (DomeLayer.label_rects, the same fonts), on a blank canvas here."""
        feed = self.feed
        layout = getattr(feed, "layout", None)
        if layout is None or not HAVE_TOOLKIT:
            return None
        from ramms_ui_tools import Canvas

        canvas = Canvas(np.zeros((layout.height, layout.width, 3), np.uint8), bgr=False)
        for rect, name, _ in DomeLayer(self._discs, self.chooser.picked).label_rects(canvas, layout):
            if rect[0] <= frame_xy[0] <= rect[2] and rect[1] <= frame_xy[1] <= rect[3]:
                return name
        return None

    def _choose_frame(self, now):
        return choose_overlay(self.chooser, self._discs, self._crop, now)

    def _start_feed(self, frame):
        if not HAVE_TOOLKIT:
            self._warn("button choice: ramms_ui_tools is not in this image: the panel's buttons only")
            return None
        renderer = self._renderer.get(RENDERER_WAIT_S) if self._renderer is not None else None
        if renderer is None:
            self._warn("button choice: no drawing worker: the panel's buttons only")
            return None
        from ramms_ui_tools import ros as uiros

        feed = uiros.overlay_feed(
            self.ctx, hz=FEED_HZ, aspect=1.0, height=FRAME_H, renderer=renderer, log=self._log, warn=self._warn
        )
        if frame is not None:
            feed.set_source(frame)
        if self._per is not None:
            self._per.on("color", feed.set_source)
        feed.start()
        return feed

    def _stop_feed(self):
        per, self._per = self._per, None
        if per is not None:
            per.on("color", None)
        feed, self.feed = self.feed, None
        if feed is not None:
            try:
                feed.stop()
            except Exception as error:  # noqa: BLE001
                self._warn(f"button choice: stopping the feed failed: {error!r}")


class RendererHolder:
    """The node's drawing worker (a ramms_ui_tools ProcessRenderer), started on first use off the caller's thread
    and kept for the node's life (starting one takes 0.2-2 s). get(timeout) waits for it; None without the toolkit or
    if it didn't start."""

    def __init__(self):
        self._r = None
        self._ready = threading.Event()
        self._started = False
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._started or not HAVE_TOOLKIT:
                return
            self._started = True
        threading.Thread(target=self._make, name="button-choice-renderer", daemon=True).start()

    def _make(self):
        try:
            from ramms_ui_tools import make_renderer

            self._r = make_renderer(process=True)
        except Exception:  # noqa: BLE001 -- no picture, the panel's buttons still work
            self._r = None
        finally:
            self._ready.set()

    def get(self, timeout_s: float = RENDERER_WAIT_S):
        self.start()
        self._ready.wait(timeout_s)
        return self._r


__all__ = [
    "HAVE_TOOLKIT",
    "DomeLayer",
    "DomeScreen",
    "RendererHolder",
    "choose_overlay",
    "discs_of",
    "pressing_overlay",
    "ripple_of",
]
