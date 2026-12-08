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


def overview_standoffs(front, hfov: float, vfov: float, inset: float, standoffs) -> list:
    """The standoffs (m in front of the front plane) of `standoffs` from which a level camera sees
    the whole front face, `inset` m behind the plane (where the items start), in order."""
    need = max(
        float(front["width"]) / 2 / math.tan(hfov / 2),
        float(front["height"]) / 2 / math.tan(vfov / 2),
    )
    return [float(s) for s in standoffs if float(s) + float(inset) >= need]
