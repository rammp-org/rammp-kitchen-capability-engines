"""Choosing the button on screen: the five domes as discs in the wrist image, which dome a tap means, and the
choose/confirm state the run waits in at the staging pose. Pure (numpy, dome_pattern's layout, capability_ui's
panels): no ROS, no drawing. dome_screen.py draws it on the engine overlay camera; node.py wires it into the run.

The geometry comes from the run's own measurement at the staging pose (press_button.measure_panel_frame_domes):
the five dome pixels (each the median over the frames that agreed) and the dome pitch. The 3-over-2 layout
(dome_pattern.LAYOUT, in units of the pitch) is fitted to those pixels as a 2D affine map, so a disc on the panel is
an ellipse in the image (an oblique view squashes it), and a tap is measured on the panel, in pitches, not in
pixels.

    Domes                the five dome pixels, the affine fit, each dome's disc, the crop that frames them, hit()
    Chooser              the choose / confirm state: taps and panel buttons in, the panel and the frame's words out
    wait_for_choice      the loop the run waits in: poll the UI, feed the Chooser, return the confirmed dome
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

import numpy as np
from capability_ui import STOP, panel_open

from button_press.dome_pattern import LAYOUT, NAMES

# What the user reads for each dome (the panel's own printing: MICRO, DEFROST, TIMER/CLOCK, STOP/ECO, START/+30SEC).
LABELS = {
    "power_level": "Power",
    "wgt_time_defrost": "Defrost",
    "timer_clock": "Timer",
    "stop_eco": "Stop/Eco",  # not "Stop": the panel's own Stop button cancels the action, and must not read the same
    "start_30s": "Start 30s",
}
# A dome's radius in pitches: the 6 mm dome on the 19.3 mm top-row pitch (button_model.DOME_R_M / DOME_PITCH_M).
DOME_R = 0.31
NOMINAL_PITCH_MM = 19.3
# A tap this far outside a dome's edge (mm on the panel) still picks it when it is the nearest. The gap between
# two neighbouring domes' edges is ~7 mm, so the nearest dome always decides.
TAP_SLACK_MM = 5.0
# The crop that frames the domes on the feed: their extent plus this many pitches on every side (room for the
# labels), widened by the frame to the image area's shape.
CROP_MARGIN = 1.0
DISC_POINTS = 32

CHOOSE, CONFIRM = "choose", "confirm"
PRESS = {"button_id": "press", "label": "Press"}
OTHER = {"button_id": "other", "label": "Choose another"}
PICK_PREFIX = "pick_"
# The orchestrator cancels a run silent for 120 s: the wait re-sends its progress this often.
BEAT_S = 20.0
POLL_S = 0.05  # poll_ui_event() keeps only the latest event: poll often, or a tap followed by a button is lost
CHOOSE_TIMEOUT_S = 600.0  # as capability_ui.PROMPT_TIMEOUT_S: no choice in this long fails the run
OVERLAY_STREAM_ID = "engine/overlay"  # RammpUI's stream_id for a tap on this engine's overlay (ramms_ui_tools.ros)
TAP_SLACK_FRAME_PX = 32.0  # a fingertip's slack on screen, px of a 720 px frame (ramms_ui_tools.taps.TAP_RADIUS_PX)

XY = tuple[float, float]


def pick_button(name: str) -> dict:
    """The panel's button for choosing `name` without a tap (the five are always offered while choosing)."""
    return {"button_id": PICK_PREFIX + name, "label": LABELS[name]}


WANTED = frozenset({PRESS["button_id"], OTHER["button_id"], *(PICK_PREFIX + n for n in NAMES)})


@dataclass(frozen=True)
class Hit:
    """What a tap meant: `name` (None: no dome), `how` ("inside" the disc, "near" it within the slack, "label": on
    its name, "none", or "off": a band or the letterbox, not the picture) and the distance from the dome's centre in
    pitches."""

    name: str | None
    how: str
    distance: float = 0.0


@dataclass(frozen=True)
class Domes:
    """The five domes of one measurement, in the wrist image's pixels (`image_size` = (w, h))."""

    px: dict  # name -> (u, v): each dome's centre, the median over the measurement's agreeing frames
    s_px: float  # the top row's pitch in px
    s_mm: float = NOMINAL_PITCH_MM  # ... and on the panel, as the layout fit measured it
    image_size: tuple = (640, 400)

    def affine(self) -> np.ndarray:
        """2 x 3: layout units (pitches; x right, y down the panel, origin the top-middle dome) -> image px, the
        least-squares fit to the five domes."""
        src = np.hstack([LAYOUT, np.ones((len(NAMES), 1))])
        dst = np.array([self.px[n] for n in NAMES], dtype=float)
        a, *_ = np.linalg.lstsq(src, dst, rcond=None)
        return a.T

    def disc(self, name: str, points: int = DISC_POINTS) -> np.ndarray:
        """The dome `name` as a polygon in image px (points x 2, float32): the circle of DOME_R pitches round its
        layout position, through the affine fit (an ellipse when the camera looks at the panel at an angle)."""
        c = LAYOUT[NAMES.index(name)]
        t = np.linspace(0.0, 2.0 * math.pi, points, endpoint=False)
        ring = np.stack([c[0] + DOME_R * np.cos(t), c[1] + DOME_R * np.sin(t), np.ones_like(t)], axis=1)
        return (ring @ self.affine().T).astype(np.float32)

    def box(self, name: str) -> tuple[float, float, float, float]:
        """The dome's disc's extent (x0, y0, x1, y1), image px."""
        p = self.disc(name)
        return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())

    def crop(self, margin: float = CROP_MARGIN) -> tuple[int, int, int, int]:
        """The image region that frames the five domes: their extent plus `margin` pitches each side, kept in the
        image (the feed widens it to the image area's shape)."""
        boxes = np.array([self.box(n) for n in NAMES])
        pad = margin * self.s_px
        w, h = self.image_size
        x0 = max(0.0, boxes[:, 0].min() - pad)
        y0 = max(0.0, boxes[:, 1].min() - pad)
        x1 = min(float(w), boxes[:, 2].max() + pad)
        y1 = min(float(h), boxes[:, 3].max() + pad)
        return int(math.floor(x0)), int(math.floor(y0)), int(math.ceil(x1)), int(math.ceil(y1))

    def to_layout(self, xy: XY) -> np.ndarray:
        """Image point -> layout units (pitches on the panel)."""
        a = self.affine()
        return np.linalg.solve(a[:, :2], np.asarray(xy, dtype=float) - a[:, 2])

    def hit(self, xy: XY, slack_px: float = 0.0) -> Hit:
        """The dome a tap at image point `xy` means: the nearest one, if the tap is inside its disc or within the
        slack of its edge; else none. The slack is TAP_SLACK_MM on the panel, or `slack_px` image px (a fingertip's
        slack on screen) if that is more."""
        q = self.to_layout(xy)
        d = np.linalg.norm(LAYOUT - q, axis=1)
        i = int(np.argmin(d))
        slack = max(TAP_SLACK_MM / max(self.s_mm, 1e-6), float(slack_px) / max(self.s_px, 1e-6))
        if d[i] <= DOME_R:
            return Hit(NAMES[i], "inside", float(d[i]))
        if d[i] <= DOME_R + slack:
            return Hit(NAMES[i], "near", float(d[i]))
        return Hit(None, "none", float(d[i]))


@dataclass(frozen=True)
class Mark:
    """The last tap, for its ripple: where (image px, or frame px when `in_frame`), when (the feed's clock) and
    whether it picked a dome."""

    xy: XY
    t: float
    hit: bool
    in_frame: bool = False


class Chooser:
    """The choose / confirm state. tap() and button() come from the run's loop; panel(), title(), info(), picked
    and mark are read by the feed's thread too (under a lock).

    CHOOSE   nothing picked: the panel offers the five buttons; a tap on a dome (or its button) picks it
    CONFIRM  one picked (yellow on the feed): "Press <name>?" with Press, Choose another; a tap on another dome
             picks that one instead; a tap on nothing says so and keeps the pick
    Press returns the picked dome's name; Choose another goes back to CHOOSE. `taps` False: no camera picture
    (the overlay could not be shown), the panel's buttons only."""

    def __init__(self, domes: Domes, taps: bool = True):
        self.domes = domes
        self.taps = taps
        self._lock = threading.Lock()
        self.picked: str | None = None
        self.note = ""  # the last tap that picked nothing, in words (cleared by the next pick)
        self.mark: Mark | None = None
        self.how = ""  # how the pick was made: "tap" or "panel"
        # frame point -> the dome whose label pill is there, or None (dome_screen sets it: the pills are placed on
        # the frame). A tap on a dome's name picks the dome.
        self.label_at = None

    @property
    def state(self) -> str:
        return CHOOSE if self.picked is None else CONFIRM

    def tap(self, xy: XY | None, frame_xy: XY, now: float, slack_px: float = 0.0) -> Hit:
        """A tap on the feed: `xy` in image px (None: a band or the letterbox), `frame_xy` where it landed on the
        frame (for the ripple there)."""
        label = self.label_at(frame_xy) if self.label_at is not None else None
        if xy is None and label is None:
            with self._lock:
                self.note = "Tap on the picture"
                self.mark = Mark(tuple(map(float, frame_xy)), now, False, True)
            return Hit(None, "off")
        hit = self.domes.hit(xy, slack_px) if xy is not None else Hit(None, "none")
        if hit.name is None and label is not None:
            hit = Hit(label, "label")
        with self._lock:
            self.mark = (
                Mark(tuple(map(float, xy)), now, hit.name is not None)
                if xy is not None
                else Mark(tuple(map(float, frame_xy)), now, True, True)
            )
            if hit.name is None:
                self.note = "No button there"
            else:
                self.picked, self.note, self.how = hit.name, "", "tap"
        return hit

    def button(self, button_id: str) -> str | None:
        """A panel button: Press returns the picked dome's name (the choice is made); a dome's button picks it;
        Choose another drops the pick. Anything else is ignored. None unless the choice is made."""
        with self._lock:
            if button_id == PRESS["button_id"] and self.picked is not None:
                return self.picked
            if button_id.startswith(PICK_PREFIX) and button_id[len(PICK_PREFIX) :] in LABELS:
                self.picked, self.note, self.how = button_id[len(PICK_PREFIX) :], "", "panel"
            elif button_id == OTHER["button_id"]:
                self.picked, self.note, self.how = None, "", ""
        return None

    def panel(self) -> tuple[str, list]:
        """(message, buttons) for the side panel, Stop not included."""
        with self._lock:
            picked, note = self.picked, self.note
        if picked is None:
            where = "Tap it on the camera picture, or choose it here." if self.taps else "Choose it here."
            head = f"{note}. " if note else ""
            return f"{head}Which button should the arm press? {where}", [pick_button(n) for n in NAMES]
        head = f"{note}: still {LABELS[picked]}. " if note else ""
        return f"{head}Press {LABELS[picked]}?", [PRESS, OTHER]

    def title(self) -> str:
        """The feed's title band."""
        picked = self.picked
        return "Tap a button to press" if picked is None else f"Press {LABELS[picked]}?"

    def info(self) -> str:
        """The feed's info band: what to do next, or what the last tap hit."""
        with self._lock:
            picked, note = self.picked, self.note
        if picked is None:
            return f"{note}: tap one of the buttons" if note else "Tap the button the arm should press"
        if note:
            return f"{note}: still {LABELS[picked]}"
        return "Press on the panel to go, or tap another"


def map_tap(layout, event) -> tuple[XY | None, XY] | None:
    """A ctx.poll_ui_event() image tap on our feed, through the frame's `layout` (ramms_ui_tools.Layout: bands,
    crop, scale, letterbox) to (image px or None off the picture, frame px). None when `event` is not such a tap
    or there is no frame yet. RammpUI reports `tap_point` in pixels of `image_size`, which need not be our frame's."""
    if layout is None or not event or event.get("type") != "image_tapped" or event.get("tap_point") is None:
        return None
    if event.get("stream_id", OVERLAY_STREAM_ID) not in ("", OVERLAY_STREAM_ID):
        return None  # the user switched the overlay to another camera: not our picture
    point, size = event["tap_point"], event.get("image_size")
    x, y = float(point[0]), float(point[1])
    if size and size[0] and size[1]:
        x, y = x * layout.width / float(size[0]), y * layout.height / float(size[1])
    return layout.to_source((x, y)), (x, y)


def slack_source_px(layout, frame_px: float = TAP_SLACK_FRAME_PX) -> float:
    """`frame_px` (px at 720 of the frame) in image px: as forgiving on screen whatever the zoom."""
    return frame_px * (layout.height / 720.0) / max(layout.scale[0], 1e-9)


def wait_for_choice(
    ctx,
    ui,
    chooser: Chooser,
    feed=None,
    *,
    title: str,
    timeout_s: float = CHOOSE_TIMEOUT_S,
    clock=time.monotonic,
    beat=None,
) -> str | None:
    """Wait at the staging pose until the user confirms a dome; returns its name. None at once when there is no UI
    (standalone: the panel can't be shown): the run then presses its `target`. Stop cancels the action (raises
    Cancelled, the arm holds). No choice within `timeout_s` raises TimeoutError.

    `ui`: capability_ui.RunUI (its send, and its _wait, which handles Stop and image taps as the rest of the
    capability's panels do); `feed`: what draws the frame (its `layout` maps taps), or None (no picture: the panel's
    buttons only); `beat()`: re-sends the run's progress every BEAT_S (the orchestrator cancels a silent run)."""
    shown = None
    deadline = clock() + timeout_s
    beat_at = clock() + BEAT_S

    def on_image_tap(event):
        got = map_tap(getattr(feed, "layout", None), event) if feed is not None else None
        if got is not None:
            xy, frame_xy = got
            chooser.tap(xy, frame_xy, clock(), slack_source_px(feed.layout))

    while True:
        message, buttons = chooser.panel()
        content = (message, tuple(b["button_id"] for b in buttons))
        if content != shown:
            if not ui.send(message, [*buttons, STOP], title=title):
                if ui.connected is False:
                    return None  # no UI session: today's behaviour, the target param
            shown = content
        got = ui._wait(WANTED, POLL_S, on_image_tap=on_image_tap)  # Stop raises Cancelled
        if got is not None:
            shown = None  # a button press ends the panel's goal: send it again
            chosen = chooser.button(got)
            if chosen is not None:
                return chosen
        elif not panel_open(ctx):
            shown = None
        now = clock()
        if now >= deadline:
            raise TimeoutError(f"no button chosen in {timeout_s / 60:.0f} min")
        if beat is not None and now >= beat_at:
            beat()
            beat_at = now + BEAT_S
