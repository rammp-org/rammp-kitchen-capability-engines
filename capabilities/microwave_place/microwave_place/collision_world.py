"""Shared PR 146 cavity geometry; legacy solid-world helpers for cavity_model=false."""

import numpy as np
from microwave_common import collision_world as shared
from microwave_common.collision_world import *  # noqa: F403


def door_box(oven, door, angle_deg, opening, outer, recess):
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
