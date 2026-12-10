"""Shared PR 146 cavity geometry; legacy solid-world helpers for cavity_model=false."""

import numpy as np
from microwave_common import collision_world as shared
from microwave_common.collision_world import *  # noqa: F403

# The microwave's door, what is true of this microwave (not read from the opener's door.json, which is going away):
# its handle-to-hinge span and height as every recorded door.json of it gives them (4,212 of 4,250 files on record,
# 12-02..12-10, all from the opener's measurement; the twin's door is the same). shared.door_box adds the door past
# the handle (6 cm, door_past_handle's default: 39.3 cm wide in all) and its 4 cm thickness.
DOOR_SPAN_M = 0.3329
DOOR_HEIGHT_M = 0.254
# The same in the shape shared.door_box reads (a closed door facing +x, its handle at the origin): sizes only; the
# box's place and heading come from the live cavity fit.
DOOR = dict(
    closed_normal=[1.0, 0.0, 0.0],
    closed_grasp_pos=[0.0, 0.0, 0.0],
    face_behind_grasp=0.067,
    hinge=[-0.067, DOOR_SPAN_M, 0.0],
    door_z=[0.0, DOOR_HEIGHT_M],
)


def door_box(oven, angle_deg, opening, outer, recess, door=DOOR):
    """The open door's box at angle_deg, registered to the live cavity: DOOR's size (no file is read)."""
    return shared.door_box(oven, door, angle_deg, 0.08, 10.0, opening, outer, recess)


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
