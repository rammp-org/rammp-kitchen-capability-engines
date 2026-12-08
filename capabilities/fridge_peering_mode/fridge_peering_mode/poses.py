"""Where shelf view puts the wrist camera, in the held fridge front's axes (items.py: depth along n,
+ = into the fridge; lateral along a, + = left as seen from the robot; height along up).

The camera is always level and upright, looking into the fridge: its optical z along n, its y
(image down) along world down, so its x is to the robot's right (level_camera). The arm places
the camera's optical frame there; the ROS side turns that into the tool frame's goal.

    scan   the camera scan_standoff_m in front of the front plane, at scan_across (a fraction
           across from the left, as seen from the robot) and each of scan_heights (fractions down
           from the top). Where cuRobo can't plan that, the other (height offset, standoff) pairs
           are tried, in order (scan_candidates)
    row    level at the middle of the row's items' height, centred across them, far enough back
           from the nearest item's face to fit all of them, with view_margin_m round them, in the
           camera's field of view, within view_standoffs_m
    grab   level, centred on the item, grab_standoff_m in front of its face

Pure (numpy). No ROS.
"""

from __future__ import annotations

import math

import numpy as np

from .items import front_basis


def level_camera(front) -> np.ndarray:
    """R_S_cam: the camera level and upright, looking along n."""
    _, B = front_basis(front)
    n, a, up = B[:, 0], B[:, 1], B[:, 2]
    return np.column_stack([-a, -up, n])


def camera_pose(front, q):
    """(position in S, R_S_cam) of a level camera at front coordinates q = (depth, lateral,
    height)."""
    o, B = front_basis(front)
    return o + B @ np.asarray(q, dtype=float), level_camera(front)


def fov(K, width: int, height: int):
    """(horizontal, vertical) field of view (rad) of a camera with intrinsics K and image size."""
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    h = math.atan(cx / fx) + math.atan((width - cx) / fx)
    v = math.atan(cy / fy) + math.atan((height - cy) / fy)
    return h, v


def face_point(front, across: float, down: float):
    """(lateral, height) of the point `across` from the left (as seen from the robot) and `down`
    from the top of the front's face, as fractions."""
    return (0.5 - across) * float(front["width"]), (0.5 - down) * float(front["height"])


def scan_candidates(front, down: float, across: float, standoffs, height_offsets) -> list:
    """Front coordinates for one scan view, in the order to try: every height offset (m, + = up)
    with every standoff (m in front of the front plane)."""
    lat, h = face_point(front, across, down)
    out = []
    for dh in height_offsets:
        for st in standoffs:
            q = (-float(st), lat, h + float(dh))
            if q not in out:
                out.append(q)
    return out


def row_view(items, hfov: float, vfov: float, margin: float, standoffs):
    """Front coordinates of the camera viewing `items` (one row), and whether they all fit within
    standoffs = (min, max) m from the nearest item's face."""
    left = max(i.lateral + i.size[1] / 2 for i in items)
    right = min(i.lateral - i.size[1] / 2 for i in items)
    top = max(i.height + i.size[2] / 2 for i in items)
    bottom = min(i.bottom for i in items)
    face = min(i.depth for i in items)
    need = max(
        ((left - right) / 2 + margin) / math.tan(hfov / 2),
        ((top - bottom) / 2 + margin) / math.tan(vfov / 2),
    )
    lo, hi = float(standoffs[0]), float(standoffs[1])
    d = min(max(need, lo), hi)
    return (face - d, (left + right) / 2, (top + bottom) / 2), need <= hi


def grab_view(item, standoff: float):
    """Front coordinates of the camera centred on `item`, `standoff` m in front of its face."""
    return (item.depth - float(standoff), item.lateral, item.height)
