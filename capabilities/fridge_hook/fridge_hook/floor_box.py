"""The fridge line-up's floor-box view (node param `ui_line_up_style: floor_box`): the microwave's floor box
(rammp-kitchen-capability-engines #173, microwave/floor_box.py; ramms_ui_tools example 13, "floorbox_fridge") drawn for
the fridge's own line-up.

Only the picture is new. What the chair is steered by is the line-up's as it was (line_up.py, #176/#180): the open's
handle detector on the wrist camera at the start pose, the fridge's front fixed in odom from its looks and looked at
again whenever the chair stands still, and the goal where #176's reference run stood (line_up.REF). The view shows the
scene camera instead of the wrist camera, with a yellow box on the floor where the chair has to be (the chair's
footprint at the goal, grown by the line-up's tolerance), green once parked in it, a map of the same box in a corner,
and the next moves in words.

The scene camera's mount is not well calibrated on gen_1_5 (its heading reads 10-25 deg off the wrist's on the 12-09/10
runs): that moves where the box is drawn on its image, never the goal, the words or the map, which come from the wrist
camera and odometry. Nothing here moves the arm or the chair."""

from __future__ import annotations

import cv2
import numpy as np
from ramms_ui_tools.canvas import Canvas
from ramms_ui_tools.lineup import box_sentence, box_zone, floorbox_overlay
from ramms_ui_tools.parking import PARKED, FloorZone, ParkBox, Parking, Pose2D, Tolerance, _ipts, _roi_draw
from ramms_ui_tools.placement import Slack, grown_box
from ramms_ui_tools.style import DARK_TEXT, SUCCESS, TEXT_LABEL_SELECTED

APPLIANCE = "fridge"


def floor_box(goal: Pose2D, tolerance: Tolerance, footprint) -> ParkBox:
    """The box to park inside: the chair's footprint at `goal` (odom), grown by the tolerance on every side
    (placement's grown_box: the larger of the move and the corners' sweep through the turn)."""
    a, s, w = tolerance.along, tolerance.across, tolerance.yaw_deg
    return ParkBox(goal, grown_box(footprint, Slack(ahead=(-a, a), left=(-s, s), yaw=(-w, w))))


class ParkedZone(FloorZone):
    """FloorZone drawn green (the style's SUCCESS) instead of yellow: the chair is parked in the box (#173's)."""

    def draw(self, canvas, layout) -> None:
        if not self.outline:
            return
        F = np.array([layout.to_frame(p) for p in self.outline])
        t = canvas.px(4)
        sx0, sy0, sx1, sy1 = layout.shown

        def paint(roi, ox, oy):
            poly = _ipts(F, ox, oy)
            mask = np.zeros(roi.shape[:2], np.uint8)
            cv2.fillPoly(mask, [poly], 255, cv2.LINE_AA, shift=4)
            Canvas(roi, canvas.bgr).tint(mask, 0, 0, SUCCESS, 0.28)
            dark, green = canvas.c(DARK_TEXT), canvas.c(SUCCESS)
            cv2.polylines(roi, [poly], True, dark, t + canvas.px(4), cv2.LINE_AA, shift=4)
            cv2.polylines(roi, [poly], True, green, t, cv2.LINE_AA, shift=4)
            if self.front:
                fr = _ipts([layout.to_frame(p) for p in self.front], ox, oy)
                cv2.polylines(roi, [fr], False, dark, 2 * t + canvas.px(4), cv2.LINE_AA, shift=4)
                cv2.polylines(roi, [fr], False, green, 2 * t, cv2.LINE_AA, shift=4)

        pad = 2 * t + canvas.px(8)
        lo, hi = F.min(axis=0) - pad, F.max(axis=0) + pad
        _roi_draw(canvas, (max(lo[0], sx0), max(lo[1], sy0), min(hi[0], sx1), min(hi[1], sy1)), paint)
        inside = F[(F[:, 0] >= sx0) & (F[:, 0] < sx1) & (F[:, 1] >= sy0) & (F[:, 1] < sy1)]
        if not self.label or len(inside) == 0:
            return
        cx, cy = F.mean(axis=0)
        px = canvas.px(TEXT_LABEL_SELECTED)
        tw, th = canvas.text_size(self.label, px)
        pw, ph = tw + 2 * canvas.px(14), th + 2 * canvas.px(5)
        x = min(max(cx - pw / 2, sx0 + canvas.px(8)), sx1 - pw - canvas.px(8))
        y = min(max(cy - ph / 2, sy0 + canvas.px(8)), sy1 - ph - canvas.px(8))
        canvas.pill(self.label, x, y, px, SUCCESS, DARK_TEXT)


def zone_for(zone: FloorZone | None, parking: Parking | None) -> FloorZone | None:
    """The box on the camera image: green once the chair is parked in it, else as drawn (yellow)."""
    if zone is None or parking is None or parking.state != PARKED:
        return zone
    return ParkedZone(zone.outline, zone.front, "parked", zone.z)


def overlay(parking: Parking | None, box: ParkBox | None, pose: Pose2D | None, T_cam_W, K, button: str):
    """The frame: the scene camera's image (its own) with `box` (odom) on the floor, seen from the camera at `T_cam_W`
    (camera <- odom, the shown frame's stamp) through `K`, the map with the box where it stands from the chair at
    `pose` (odom), and the line-up's words. Any of them None: drawn without it ("Looking for the fridge")."""
    zone = None
    if box is not None and T_cam_W is not None and K is not None:
        zone = box_zone(box, T_cam_W, K)
    if parking is not None and box is not None and pose is not None:
        from dataclasses import replace

        parking = replace(parking, box=box.moved(pose.inverse()))  # the map draws the box, not the chair-sized goal
    return floorbox_overlay(parking, zone_for(zone, parking), appliance=APPLIANCE, button=button)


def sentence(parking: Parking, button: str, anyway: str):
    """The panel's words and their key (box_sentence): drive into the box, then press `button`."""
    return box_sentence(parking, APPLIANCE, button, anyway)
