"""Which cup is the drinking cup: a blue handle beside it in the scan image (Alex 12-09: only the
real drinking cup's label says "cup: blue handle"; every other cup or mug says "cup").

The drinking cup is a white tumbler with a blue handle (cup_grab.py), the handle's window 8.5 cm
from the cup's axis, 4.5 to 11 cm above its bottom. For each cup the scan found, a band beside it
on each side, in the vertical plane through its axis parallel to the fridge front
(RING_M across, UP_M above its bottom: the handle wherever it stands, left or right), is projected
onto the scan image it was found in; the cup has a blue handle when enough of that band is blue
(BLUE_FRAC). Pixels inside another item's box that is not a cup (the blue bowl, a can's blue label)
don't count. About 1 ms a cup: no SAM 3 call, no depth.

Measured on the 12-09 snorlax scan (/tmp/fpm_model 20261209-153054: the drinking cup, found twice,
beside the blue bowl; a white mug; a red-and-white cup): the drinking cup's band 16 and 19% blue on
its handle's side, every other band 0%. The blue in that image is dark (the handle's pixels
around RGB 0, 25, 45): the thresholds below take V from 18.

Pure: numpy and cv2. No ROS.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .items import from_front, project_box, to_front

CUP = "cup"
BLUE_HSV = ((98, 150, 18), (125, 255, 255))  # OpenCV HSV (H 0-180): blue, saturated, even dark
RING_M = (0.04, 0.13)  # the band's inner and outer edge from the cup's axis, across (m)
UP_M = (0.03, 0.12)  # its bottom and top above the cup's bottom (m)
BLUE_FRAC = 0.06  # this much of the band blue: a handle (the 12-09 cup: 0.16 and 0.19)
MIN_BLUE_PX = 30  # and at least this many blue pixels


def blue_mask(image: np.ndarray, bgr: bool) -> np.ndarray:
    """H x W bool: the image's blue pixels (BLUE_HSV)."""
    hsv = cv2.cvtColor(np.ascontiguousarray(image[..., :3]),
                       cv2.COLOR_BGR2HSV if bgr else cv2.COLOR_RGB2HSV)  # fmt: skip
    return cv2.inRange(hsv, BLUE_HSV[0], BLUE_HSV[1]) > 0


def _project(T_cam_S, K, pts_S) -> np.ndarray | None:
    P = np.c_[np.asarray(pts_S, dtype=float), np.ones(len(pts_S))] @ np.asarray(T_cam_S).T
    if np.any(P[:, 2] <= 0.02):
        return None
    uv = P[:, :3] @ np.asarray(K, dtype=float).T
    return uv[:, :2] / uv[:, 2:3]


def bands(item, front, T_cam_S, K) -> dict:
    """{+1 (left as the user sees it), -1 (right): the band's corners on the image (4 x 2 px),
    or None behind the camera}."""
    depth, lateral, _ = to_front(front, np.asarray(item.center, dtype=float))
    h0, h1 = item.bottom + UP_M[0], item.bottom + UP_M[1]
    out = {}
    for side in (1, -1):
        a0, a1 = lateral + side * RING_M[0], lateral + side * RING_M[1]
        corners = [
            from_front(front, (depth, a, h)) for a, h in ((a0, h0), (a1, h0), (a1, h1), (a0, h1))
        ]
        out[side] = _project(T_cam_S, K, corners)
    return out


def blue_beside(item, others, front, blue: np.ndarray, T_cam_S, K) -> tuple[int, float]:
    """(the side with a blue handle, +1 left / -1 right, or 0; its band's blue fraction): `blue`
    the scan image's blue_mask, `others` the scan's other items (their boxes, if not cups, are
    left out)."""
    h, w = blue.shape
    keep_out = np.zeros((h, w), bool)
    for o in others:
        if o.cls == CUP or o.item_id == item.item_id:
            continue
        b = project_box(o, front, T_cam_S, K)
        if b is not None:
            x0, y0 = max(int(np.floor(b[0])), 0), max(int(np.floor(b[1])), 0)
            x1, y1 = min(int(np.ceil(b[2])), w), min(int(np.ceil(b[3])), h)
            keep_out[y0:y1, x0:x1] = True
    best = (0, 0.0)
    for side, uv in bands(item, front, T_cam_S, K).items():
        if uv is None:
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 1)
        region = m.astype(bool)
        area = int(region.sum())
        if area == 0:
            continue
        n = int((region & blue & ~keep_out).sum())
        frac = n / float(area)
        if n >= MIN_BLUE_PX and frac >= BLUE_FRAC and frac > best[1]:
            best = (side, frac)
    return best


def mark(items, stills, front, image_array, log=lambda s: None) -> list:
    """The items, each cup with handle=True when a blue handle is beside it in the scan image it
    was found in (the still of its stamp, else the last); image_array(still.image) -> (array,
    bgr). Logged per cup."""
    items = list(items)
    if not stills or not any(i.cls == CUP for i in items):
        return items
    by_stamp = {s.stamp_ns: s for s in stills}
    masks = {}
    out = []
    for i in items:
        if i.cls != CUP:
            out.append(i)
            continue
        still = by_stamp.get(i.stamp_ns, stills[-1])
        if id(still) not in masks:
            arr, bgr = image_array(still.image)
            masks[id(still)] = None if arr is None or arr.ndim != 3 else blue_mask(arr, bgr)
        blue = masks[id(still)]
        side, frac = (
            (0, 0.0) if blue is None else blue_beside(i, items, front, blue, still.T_cam_S, still.K)
        )
        log(
            f"scan: {i.item_id}: "
            + (
                f"a blue handle on its {'left' if side > 0 else 'right'} ({frac:.0%} of the band)"
                if side
                else "no blue handle beside it"
            )
        )
        out.append(replace(i, handle=bool(side)))
    return out
