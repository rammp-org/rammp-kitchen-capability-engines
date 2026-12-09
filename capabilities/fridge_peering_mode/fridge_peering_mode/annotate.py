"""Shelf view's drawing on the wrist feed: what the user sees on the touchscreen.

The frame is the demo's UI toolkit's (ramms_ui_tools, vendored in shared/ramms_ui_tools; its
docs/STYLE_GUIDE.md is the demo's UI style): render() takes a wrist colour image and an Overlay and
returns a NEW frame of a given aspect (RammpUI shows the feed in a square panel: ui_overlay_aspect
1.0), never modifying its input:

    title band   slate, the row ("Row 1 of 2") or "Scanning the fridge", white
    image area   the wrist image (the pan's crop widened to the area's shape where the image
                 allows, the rest letterboxed), the items' boxes with rounded label pills placed
                 so none overlap (the selected one yellow with dark text, the others blue with
                 white text), the golden scanning line (and its sparkles), a message pill
    info band    slate: the joystick hints (shrunk to fit, every hint whole), or the exit
                 countdown (the band fills yellow from the left, "Hold > to exit"), or the
                 message when there are no hints

Text is Lexend SemiBold (the toolkit's default, RammpUI's HUD font), drawn once per (string, size)
and cached; arrows are polygons. Layers (overlay.layers) draw anything more: the tap ripple, the
drive and back-off guides (drive_guide.py). Pure numpy + cv2 + PIL: no ROS. Sizes are px of a
720 px tall frame, scaled with the frame's height.

This module keeps shelf view's own words and its countdown's sides; everything drawn is the
toolkit's, re-exported here so the rest of the package has one place to import it from.
"""

from __future__ import annotations

from ramms_ui_tools import (
    Box,
    Countdown,
    Overlay,
    fit_region,
    font_name,
    frame_size,
    layout_for,
    render,
    style,
    text_alpha,
)

SIDES = ("left", "right", "up", "down")
ARROWS = ("<", ">", "^", "v")  # each side's arrow, drawn as a triangle
SCANNING_TEXT = "Scanning the fridge"
NOMINAL_H = style.NOMINAL_H

__all__ = [
    "ARROWS",
    "Box",
    "Countdown",
    "NOMINAL_H",
    "Overlay",
    "SCANNING_TEXT",
    "SIDES",
    "countdown",
    "fit_region",
    "font_name",
    "frame_size",
    "layout_for",
    "render",
    "row_title",
    "text_alpha",
]


def row_title(index: int, count: int) -> str:
    """'Row 1 of 2' for the first of two rows (index from 0)."""
    return f"Row {index + 1} of {count}"


def countdown(side: str, fraction: float) -> Countdown:
    """The exit countdown for a stick held toward `side`: the info band fills yellow from the left
    by `fraction`, "Hold <arrow> to exit" in the middle (the same for every side)."""
    if side not in SIDES:
        raise ValueError(f"countdown side {side!r}: not one of {SIDES}")
    return Countdown(
        min(max(float(fraction), 0.0), 1.0), f"Hold {ARROWS[SIDES.index(side)]} to exit"
    )
