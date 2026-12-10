"""Everything left of where the place starts is off limits; the open door is not modelled.

The arm starts right of the open door, and the chair may stand at any angle to the oven: going straight ahead of the
chair could run into the door. So left and right are the oven's (place_motion.Oven's A, + = left): two walls parallel
to its axis, along the door (DOOR_S in front of the oven, in slices) and behind it, each with its face just left of the
leftmost point that the arm, the hand and the held container have there at the start. The place then only goes right
and in, whatever the door's angle and the chair's.
"""

from pathlib import Path

import numpy as np
import yaml

from . import place_motion

DOOR_SLICES = 6
DOOR_S = -0.45  # m: the door reaches this far in front of the opening's plane ...
REACH_S = -1.4  # m: ... and the wall behind that, to behind the arm's base
DOWN_UP = (-0.40, 0.80)  # m: the walls span this far under and over the opening's bottom edge
THICK = 0.40  # m
GAP = 0.002  # m: the checked wall's face this much more than clear_min left of the start
NAME = "left_of_start"  # ... _door, _behind


def box(oven, face, zone, name=NAME):
    """The wall over the S range `zone`, from A = face leftward."""
    return oven.box(name, (face, face + THICK), zone, DOWN_UP)


def left_edge(model, held, q, oven, zone, arm=True):
    """(A the wall over `zone` may stand at without the arm, hand or held container touching it at joints q: the
    leftmost of their points there; which)."""
    face = float(oven.to_oven(model.fk(q)[None, :3, 3])[0, 0]) + 0.40  # within the clearance query's 0.5 m of the hand
    d, what = None, ""
    while d is None or d > 0.45:  # nothing within the query's reach: nearer
        face -= 0.0 if d is None else 0.30
        checker = place_motion.Checker(model, [box(oven, face, zone)])
        try:
            d, what = held.clearance(model.fk(q), checker.bodies)
            if arm:
                d, what = min((d, what), checker.clearance(q, True))
        finally:
            checker.close()
    return face - float(d), what.split(" vs ")[0]


def walls(model, held, q, oven, recess, clear_min, max_left=0.0):
    """(the walls' boxes, info) for the start joints q, `max_left` (m) further left than the arm is there. Along the
    door the wall is in DOOR_SLICES steps: each stands left of what the arm has beside it, but nothing is let further
    left than the container (or the opening's left edge, where the door hangs) just because some other part of the arm,
    further out, is."""
    from . import microwave_detection

    bowl, _ = left_edge(model, held, q, oven, (REACH_S, -recess), arm=False)
    floor = min(bowl, microwave_detection.OPENING[0] / 2)
    at = np.linspace(DOOR_S, -recess, DOOR_SLICES + 1)
    zones = [("behind", (REACH_S, DOOR_S))] + [(f"door_{k}", (at[k], at[k + 1])) for k in range(DOOR_SLICES)]
    boxes, info = [], dict(container_left_edge_m=bowl)
    for part, zone in zones:
        edge, what = left_edge(model, held, q, oven, zone)
        if edge < floor:
            edge, what = floor, "the container"
        boxes.append(box(oven, edge + max_left + clear_min + GAP, zone, f"{NAME}_{part}"))
        info[part] = dict(left_edge_m=edge, of=what)
    return boxes, info


def chair_boxes(config_path, padding):
    """The planner's own chair and occupant (its config's layers), each box grown by its padding: the straight
    transit, which cuRobo doesn't plan, is checked against them."""
    path = Path(config_path)
    out = []
    for layer in yaml.safe_load(path.read_text())["layers"]:
        data = yaml.safe_load((path.parent / layer).read_text())
        for b in data["obstacles"]:
            out.append(
                dict(
                    name=f"{data['layer']}_{b['name']}",
                    position=b["position"],
                    rpy_deg=b.get("rpy_deg", [0.0, 0.0, 0.0]),
                    dims=[d + 2 * padding for d in b["dims"]],
                )
            )
    return out
