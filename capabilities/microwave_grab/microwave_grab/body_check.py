"""The user's body, for the drive-out's return home: every point of the planned path at least `clear_m` from the
person cuRobo plans around, measured on the arm model (place_motion.Checker: every arm and gripper link, the
gripper closed; the held container is not modelled).

The boxes are the robot's planner layer `person` (rammp-deployments december_2026/config/robots/<robot>/curobo/
layer_mebot_person.yaml), copied into chair/ by `make sync-chair` (chair/SOURCE records the commit), as door_common
and place_container do. They are unpadded in arm_mount; cuRobo pads them by 2 cm, this check asks for clear_m
(0.10 m: fridge_peering_mode's move_guard rule, PR #153, from a chair run 12-08 where a move came "really close" to
the user). gen_1_5's home preset is 10.6 cm from the lap box (arm_half_arm_1_link), its take-out view 11.1 cm.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

CHAIR_DIR = Path(__file__).parent / "chair"
WITHIN_EXTRA_M = 0.05  # distances are looked for this far past clear_m


def person_boxes(chair_dir=CHAIR_DIR):
    """The person layer's boxes as place_motion.Checker takes them (name, position, rpy_deg, dims), unpadded.
    A missing or unreadable file raises: no boxes must never mean no check."""
    data = yaml.safe_load((Path(chair_dir) / "layer_mebot_person.yaml").read_text())
    boxes = [
        dict(
            name=f"person/{o['name']}",
            position=[float(v) for v in o["position"]],
            rpy_deg=[0.0, 0.0, 0.0],
            dims=[float(v) for v in o["dims"]],
        )
        for o in data["obstacles"]
    ]
    if not boxes:
        raise ValueError(f"{chair_dir}/layer_mebot_person.yaml has no boxes")
    return boxes


def path_clearance(make_checker, samples, clear_m, checkpoint=lambda: None):
    """(least distance m, its "link vs box", '' or why the path is refused) over `samples` (joint vectors, already
    dense), the gripper closed. `make_checker(within)`: a place_motion.Checker on person_boxes(); closed here."""
    checker = make_checker(float(clear_m) + WITHIN_EXTRA_M)
    worst = (np.inf, "")
    try:
        for i, q in enumerate(samples):
            checkpoint()
            distance, pair = checker.clearance(np.asarray(q, dtype=float), closed=True)
            if distance < worst[0]:
                worst = (float(distance), pair)
            if distance < clear_m:
                return (
                    float(distance),
                    pair,
                    f"point {i} of the path comes {distance * 100:.1f} cm from the user ({pair}; needs "
                    f"{clear_m * 100:.0f} cm)",
                )
    finally:
        checker.close()
    return worst[0], worst[1], ""
