"""Shelf view's digital pan, option (b) of docs/shelf_view.md: the arm stays still after the scan
and a flick changes the part of a stored wrist image that is shown.

    Still     one wrist colour image the scan detected in, with the camera's pose and intrinsics
              at its stamp: the items' 3D boxes project onto it (items.project_box) with no new
              detection
    best      the still that shows a row: the one with most of the row's items wholly inside it,
              then the one where the row is nearest the image's centre
    crop      the part of the still shown: the image's aspect, wide enough for the row's items
              with pan_margin round them but at most pan_max_zoom times zoomed in (and never
              narrower than the selected item), centred on the selected item, kept inside the
              image
    overview  the standoffs from the front plane at which one level camera sees the whole front
              face (the scan's overview: both shelves in one image)
    live      pan_live: the row's boxes projected into the live wrist frame (its camera pose at
              its stamp) and the crop made on them by the same rule, so the arm's twitches show;
              refused (the still shown instead) when a box the still showed whole leaves the frame
    follow    the live crop smoothed: a deadband against projection noise, then an exponential
              approach (a flick moves from its first frame)

Pure (numpy). No ROS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .items import project_box

LABEL_FRAC = 0.07  # a label tag's height, as a fraction of the image's height (unzoomed)


@dataclass(frozen=True)
class Still:
    image: object  # the colour image (a sensor_msgs/Image on the robot)
    T_cam_S: np.ndarray  # S -> camera optical frame at the image's stamp
    K: np.ndarray  # intrinsics at the image's size
    width: int
    height: int
    stamp_ns: int = 0


def boxes_on(still: Still, items, front) -> dict:
    """{item_id: (x0, y0, x1, y1) on the still, or None behind the camera}."""
    return {i.item_id: project_box(i, front, still.T_cam_S, still.K) for i in items}


def _inside(box, w: int, h: int) -> bool:
    return box is not None and box[0] >= 0 and box[1] >= 0 and box[2] <= w and box[3] <= h


def best(stills, items, front):
    """The index of the still that shows `items` (one row) best, or None with no stills."""
    if not stills:
        return None

    def score(k):
        s = stills[k]
        boxes = [b for b in boxes_on(s, items, front).values() if b is not None]
        whole = sum(_inside(b, s.width, s.height) for b in boxes)
        if not boxes:
            return (whole, -math.inf)
        cx = np.mean([(b[0] + b[2]) / 2 for b in boxes]) / s.width - 0.5
        cy = np.mean([(b[1] + b[3]) / 2 for b in boxes]) / s.height - 0.5
        return (whole, -math.hypot(cx, cy))

    return max(range(len(stills)), key=score)


def crop(row_boxes, selected_box, width: int, height: int, max_zoom: float, margin: float):
    """(x0, y0, x1, y1) integer pixels of the part of a width x height image to show: its aspect,
    the row's boxes (margin: a fraction of the image's width round them) if that is at most
    max_zoom times zoomed in, never narrower than the selected box with its margin, centred on the
    selected box, inside the image. None when the whole image is shown."""
    boxes = [b for b in row_boxes if b is not None]
    if selected_box is not None:
        boxes.append(selected_box)
    if not boxes:
        return None
    pad = margin * width
    aspect = height / float(width)
    # room above the top box for its label tag (annotate: ~6% of the shown height at 480p)
    x0, y0 = min(b[0] for b in boxes) - pad, min(b[1] for b in boxes) - pad - LABEL_FRAC * height
    x1, y1 = max(b[2] for b in boxes) + pad, max(b[3] for b in boxes) + pad
    cw = max(x1 - x0, (y1 - y0) / aspect, width / max(1.0, float(max_zoom)))
    if selected_box is not None:  # the selected item is never cut
        sb = selected_box
        cw = max(
            cw, sb[2] - sb[0] + 2 * pad, (sb[3] - sb[1] + 2 * pad + LABEL_FRAC * height) / aspect
        )
    cw = min(cw, float(width), height / aspect)
    ch = cw * aspect
    if cw >= width - 0.5:
        return None
    ref = selected_box if selected_box is not None else (x0, y0, x1, y1)
    cx = (ref[0] + ref[2]) / 2
    cy = (min(b[1] for b in boxes) + max(b[3] for b in boxes)) / 2  # the row's middle height
    if selected_box is not None and ch < y1 - y0:  # too short for the row: on the selected one
        cy = (selected_box[1] + selected_box[3]) / 2
    left = min(max(cx - cw / 2, 0.0), width - cw)
    top = min(max(cy - ch / 2, 0.0), height - ch)
    return (int(round(left)), int(round(top)), int(round(left + cw)), int(round(top + ch)))


@dataclass(frozen=True)
class LiveView:
    boxes: dict  # {item_id: (x0, y0, x1, y1) on the live frame, or None behind the camera}
    crop: tuple | None  # the crop on the live frame (crop()), None for the whole frame
    why: str = ""  # not shown live (a box left the frame): the still is shown instead


def live_view(still, items, selected_id, front, T_cam_S, K, width, height, max_zoom, margin):
    """The row `items` on a live frame (width x height, camera T_cam_S at its stamp, intrinsics K):
    their boxes and the crop on them, centred on `selected_id`, as crop() makes it on the still.
    `why` is set when an item the still shows whole is not whole on the live frame."""
    boxes, out = {}, []
    for i in items:
        b = boxes[i.item_id] = project_box(i, front, T_cam_S, K)
        if not _inside(b, width, height):
            on_still = project_box(i, front, still.T_cam_S, still.K)
            if _inside(on_still, still.width, still.height):
                out.append(i.item_id)
    if out:
        return LiveView(boxes, None, f"{', '.join(out)} out of the live frame")
    sel = boxes.get(selected_id) if selected_id is not None else None
    return LiveView(boxes, crop(list(boxes.values()), sel, width, height, max_zoom, margin))


def overview_standoffs(front, hfov: float, vfov: float, inset: float, standoffs) -> list:
    """The standoffs (m in front of the front plane) of `standoffs` from which a level camera sees
    the whole front face, `inset` m behind the plane (where the items start), in order."""
    need = max(
        float(front["width"]) / 2 / math.tan(hfov / 2),
        float(front["height"]) / 2 / math.tan(vfov / 2),
    )
    return [float(s) for s in standoffs if float(s) + float(inset) >= need]


def ease_in_out(u: float) -> float:
    """Sine ease-in-out on [0, 1]: moves from the first frame (6.7% at a sixth), stops smooth."""
    u = min(max(float(u), 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * u)


class CropTween:
    """The crop shown, eased from the old one to a new target over `duration` s (centre and zoom
    together: both crops have the image's aspect). A new target mid-way starts from where the
    shown crop is. `lead` (s): how far into the tween its first frame is, so the first frame after
    a flick already moves. A new image (`key`) or no crop jumps. Pure."""

    def __init__(self, duration: float = 0.25, lead: float = 0.0):
        self.duration, self.lead = float(duration), float(lead)
        self._key = None
        self._from = self._to = None
        self._t0 = 0.0

    def at(self, target, full, key, now: float):
        """The crop (x0, y0, x1, y1) to draw now, or None for the whole image. `full`: the whole
        image as a crop, (0, 0, width, height)."""
        goal = tuple(float(v) for v in (full if target is None else target))
        if key != self._key or self._to is None:
            self._key, self._from, self._to = key, goal, goal
        elif goal != self._to:
            self._from, self._to, self._t0 = self.shown(now), goal, now - self.lead
        out = self.shown(now)
        if all(abs(a - b) < 0.5 for a, b in zip(out, full, strict=True)):
            return None
        return tuple(int(round(v)) for v in out)

    def shown(self, now: float):
        if self._from is None:
            return self._to
        e = ease_in_out((now - self._t0) / self.duration if self.duration > 0 else 1.0)
        return tuple(a + (b - a) * e for a, b in zip(self._from, self._to, strict=True))

    def moving(self, now: float) -> bool:
        return self._from != self._to and now - self._t0 < self.duration


class CropFollow:
    """The live crop shown, following a target that moves every frame: the target is taken only
    when it has moved more than `deadband` px from the last one taken (projection noise does not
    jitter the view), and the shown crop approaches it exponentially with time constant `tau` s (a
    flick's new target moves from its first frame; ~95% there in 3 tau). Both crops have the
    frame's aspect, so every step does. A new `key` (the frame's size) or reset() jumps. Pure."""

    def __init__(self, tau: float = 0.08, deadband: float = 2.0):
        self.tau, self.deadband = float(tau), float(deadband)
        self.reset()

    def reset(self) -> None:
        self._key = self._goal = self._shown = None
        self._t = 0.0

    def at(self, target, full, key, now: float):
        """The crop (x0, y0, x1, y1) to draw now, or None for the whole frame. `full`: the whole
        frame as a crop, (0, 0, width, height)."""
        goal = tuple(float(v) for v in (full if target is None else target))
        if key != self._key or self._shown is None:
            self._key, self._goal, self._shown = key, goal, goal
        else:
            if max(abs(a - b) for a, b in zip(goal, self._goal, strict=True)) > self.deadband:
                self._goal = goal
            dt = max(0.0, float(now) - self._t)
            a = 1.0 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
            self._shown = tuple(
                s + (g - s) * a for s, g in zip(self._shown, self._goal, strict=True)
            )
        self._t = float(now)
        if all(abs(a - b) < 0.5 for a, b in zip(self._shown, full, strict=True)):
            return None
        return tuple(int(round(v)) for v in self._shown)
