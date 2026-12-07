"""The open microwave at true size, in arm_mount: the hollow cavity and the open door, from the cavity fit.

From microwave_grab's collision_world.py (the cavity model, PR #110), the parts the place uses: no ROS dependency.
The saved closed-door record (door.json) supplies the door's width and height only; where the door stands comes
from the live cavity fit.
"""

import json
from pathlib import Path

import numpy as np


class InvalidGeometry(ValueError):
    pass


def _vector(value, name):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise InvalidGeometry(f"{name} must contain three finite coordinates")
    return a


def door_box(oven, door, angle_deg, opening, outer, recess):
    """Keep saved door dimensions, registering its inner edge to the live cavity left/front edge.

    A left-hinged door opens outward at the configured angle (90 degrees by
    default). The angle is assumed, not newly observed: the saved
    door_open_deg is not read (the opener's last write may be stale). Saved
    coordinates supply dimensions only; placement and heading come from the
    live cavity.
    """
    opening_width, opening_height = opening
    n = _vector(door["closed_normal"], "closed_normal")
    if np.linalg.norm(n[:2]) < 1e-6:
        raise InvalidGeometry("invalid closed door normal")
    n = np.r_[n[:2] / np.linalg.norm(n[:2]), 0.0]
    hinge = _vector(door["hinge"], "hinge")
    grasp = _vector(door["closed_grasp_pos"], "closed_grasp_pos")
    face_off = float(door.get("face_behind_grasp", 0.067))
    thickness = float(door.get("door_t", 0.04))
    past = float(door.get("door_past_handle", 0.06))
    heights = np.asarray(door["door_z"], dtype=float)
    if heights.shape != (2,) or not np.isfinite(heights).all() or heights[1] <= heights[0]:
        raise InvalidGeometry("door_z must contain measured bottom and top heights")
    if not np.isfinite([face_off, thickness, past, angle_deg]).all():
        raise InvalidGeometry("invalid door settings")
    if not (0 < angle_deg <= 120 and 0 < thickness < 0.15 and 0 <= past < 0.2 and 0 < face_off < 0.3):
        raise InvalidGeometry("invalid door dimensions or opening angle")
    # Use the saved relative span only to size the door. Its absolute hinge,
    # normal and heights are not registration constraints on the live cavity.
    face = grasp - n * face_off
    span = hinge - face
    along = span - n * float(span @ n)
    width = float(np.linalg.norm(along[:2])) + past
    if not 0.2 < width < 0.7:
        raise InvalidGeometry("implausible handle-to-hinge door width")
    # One live frame for the body, cavity and door: the saved hinge locates
    # no collision box. Its handle-to-hinge span supplies the door width only.
    a0, a1, z0, z1 = np.asarray(outer, dtype=float)
    if not np.isfinite([a0, a1, z0, z1, recess]).all() or recess <= 0:
        raise InvalidGeometry("invalid live exterior bounds")
    if not a0 < -opening_width / 2 < opening_width / 2 < a1 or not z0 < 0 < opening_height < z1:
        raise InvalidGeometry("live exterior must surround cavity before registering door")
    # At 90 degrees, the slab's rightmost surface is exactly the cavity's
    # left edge. Its whole thickness extends left, away from the opening.
    hinge = oven.b0 + opening_width / 2 * oven.w - recess * oven.n
    n, toward_hinge = -oven.n, oven.w
    # A left hinge opens outward with negative yaw about world up.
    a = -np.radians(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    centre = hinge + rot @ (-toward_hinge * width / 2 + n * thickness / 2)
    centre[2] = float(oven.b0[2] + (z0 + z1) / 2)
    normal = rot @ n
    return dict(
        name="microwave_open_door",
        position=centre.tolist(),
        dims=[thickness, width, float(heights[1] - heights[0]) + 0.04],
        rpy_deg=[0.0, 0.0, float(np.degrees(np.arctan2(normal[1], normal[0])))],
    )


def read_door(path):
    """Read saved dimensions; timestamps do not determine geometric validity."""
    path = Path(path)
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise InvalidGeometry("door.json must contain an object")
    return data


def fixed_outer_bounds(opening, panel_width, border, left_wall):
    """A increases left: the control panel starts at the cavity's right edge."""
    width, height = opening
    values = [width, height, panel_width, border, left_wall]
    if not np.isfinite(values).all() or min(values) <= 0:
        raise InvalidGeometry("fixed microwave dimensions must be positive and finite")
    return [-width / 2 - panel_width, width / 2 + left_wall, -border, height + border]


THICK = 0.06  # every cavity box grown outward (into the shell, the counter) by this


def cavity_boxes(oven, opening, depth, recess, floor, outer, wall, thick=THICK):
    """The open microwave around the cavity at true size, in arm_mount: the control panel / right wall, the left wall,
    the ceiling, the back, the bottom frame under the opening and the turntable glass `floor` over it."""
    width, height = opening
    a0, a1, z0, z1 = np.asarray(outer, dtype=float)
    values = [width, height, depth, recess, floor, wall, thick]
    if not np.isfinite(values).all() or min(width, height, depth, recess, wall, thick) <= 0:
        raise InvalidGeometry("invalid cavity dimensions")
    w2, back = width / 2, depth + wall
    return [
        oven.box("microwave_control_panel", (a0 - thick, -w2), (-recess, back + thick), (z0 - thick, z1 + thick)),
        oven.box("microwave_left_wall", (w2, a1 + thick), (-recess, back + thick), (z0 - thick, z1 + thick)),
        oven.box("microwave_top", (-w2, w2), (-recess, back + thick), (height, z1 + thick)),
        oven.box("microwave_bottom", (-w2, w2), (-recess, back + thick), (z0 - thick, 0.0)),
        oven.box("microwave_glass", (-w2, w2), (0.0, depth), (-thick, floor)),
        oven.box("microwave_back", (-w2, w2), (depth, back + thick), (0.0, height)),
    ]


def body_box(oven, depth, recess, outer, wall):
    """The oven's body as one solid box (cuRobo's transit ends outside it: the planner needs no cavity)."""
    a0, a1, z0, z1 = np.asarray(outer, dtype=float)
    return oven.box("microwave", (a0, a1), (-recess, depth + wall), (z0, z1))


SWEEP_STEP = 0.07  # m, between the copies of the door swept_door adds


def swept_door(oven, door, length):
    """The door as the arm passes it on the line in, for the planner's choice of posture at the pre-insert pose:
    copies of the door's box shifted out of the oven (toward the chair) in steps up to `length`. The hand going in by
    `length` is the door coming out by it, so a transit that ends clear of these copies ends with the forearm on the
    mouth's side of the door, and it stays there as the hand goes in. Not real obstacles: the planner's only."""
    count = int(np.ceil(length / SWEEP_STEP)) if length > 0 else 0
    return [
        {
            **door,
            "name": f"{door['name']}_swept_{i}",
            "position": (np.asarray(door["position"]) - oven.n * length * i / count).tolist(),
        }
        for i in range(1, count + 1)
    ]
