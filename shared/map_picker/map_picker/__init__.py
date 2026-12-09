"""A preplanned map of table spots, picked by the user on the scene camera's live image (picture.py).

A capability plans its motion offline at every spot of a grid over a table, from one start pose, and keeps the
plans with a map of which spots planned (SpotMap: map.npz). While the user picks, nothing is planned: each scene
camera frame shows the table where a planned spot is seen as table in full colour, the rest dimmed (look, render),
and a tap snaps to the nearest such spot (tapped). The capability then runs that spot's stored plan."""

from .images import depth_metres, rgb_array
from .picture import (
    OUT_SIZE,
    OVERLAY_STREAM,
    SCENE_STREAM,
    SpotMap,
    crop_box,
    fit_plane,
    image_msg_fields,
    look,
    render,
    tap_xy,
    tapped,
)

__all__ = [
    "OUT_SIZE",
    "OVERLAY_STREAM",
    "SCENE_STREAM",
    "SpotMap",
    "crop_box",
    "depth_metres",
    "fit_plane",
    "image_msg_fields",
    "look",
    "render",
    "rgb_array",
    "tap_xy",
    "tapped",
]
