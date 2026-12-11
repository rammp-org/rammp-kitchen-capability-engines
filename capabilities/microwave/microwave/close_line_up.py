"""The close's floor box (#217's, floor_box.close_target) with a goal for each hand (node param `ui_close_line_up`).

Where the chair stands decides whether the close plans, and the good places differ with the hand: an empty hand reaches
over the open door from the open's view pose; a hand carrying the container microwave_grab took out keeps it level,
which needs the microwave nearer and further right (config/close_placement.json: a target and its tolerance for each,
from the close's own planner run over a grid of placements, data/mw_close_level/feasible_1210).

So the goal is this hand's target, put in odom through the door (scene_door: the microwave in the orchestrator's world
state, arm_mount) and where the chair stands as it is read (its CHAIR_KEY). Once the person presses Close the door (or
Close anyway), the close reads the microwave from the world state again and plans on where it is then: nothing is
carried over from the open. A close that still finds no plan from where the chair stands (`plan_refused`) says the box
comes again.

Nothing here moves the arm or the chair. Needs ramms_ui_tools (floor_box, line_up) only for `tolerance` and `goal`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

CLOSE_PLACEMENT = "close_placement.json"  # the package's config: the close's targets, empty and holding
POINT_KEYS = ("closed_handle", "closed_grasp_pos", "hinge", "hinge_pivot", "detected_edge", "door_mid")  # the door's
VECTOR_KEYS = ("closed_normal",)
CHAIR_KEY = "chair_in_odom"  # floor_box.CHAIR_KEY: base_link in odom when the door was read
NO_PLAN = "no plan passes every gate"  # close_door's refusal when no push plans from where the chair stands


def _T(x=0.0, y=0.0, yaw=0.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = (x, y)
    return T


def planar(T) -> np.ndarray:
    """The level part of a rigid 4x4 (x, y and the turn about up): the chair drives on a level floor."""
    T = np.asarray(T, float)
    return _T(T[0, 3], T[1, 3], math.atan2(T[1, 0], T[0, 0]))


def close_placement() -> dict:
    """config/close_placement.json (installed in the package's share, or next to the source)."""
    try:
        from ament_index_python.packages import get_package_share_directory

        path = Path(get_package_share_directory("microwave")) / "config" / CLOSE_PLACEMENT
    except Exception:  # noqa: BLE001 -- not installed (tests): the source tree's
        path = Path(__file__).resolve().parents[1] / "config" / CLOSE_PLACEMENT
    return json.loads(path.read_text())


def mode(holding) -> str:
    return "holding" if holding else "empty"


def microwave_in_arm(handle, normal) -> np.ndarray:
    """The microwave's frame (placement.py: origin at the closed handle, x out of the door, level) in the arm's,
    as a level 4x4 (heights are left out: the chair doesn't change them)."""
    n = np.asarray(normal, float)[:2]
    n = n / np.linalg.norm(n)
    if float(n @ -np.asarray(handle, float)[:2]) < 0:  # outward: toward the arm base
        n = -n
    return _T(float(handle[0]), float(handle[1]), math.atan2(n[1], n[0]))


def arm_in_microwave(chair) -> np.ndarray:
    """The arm base's level pose in the microwave's frame for a placement {out_m, right_m, yaw_deg} (placement.py's
    chair_in_microwave, inverted: yaw_deg + turns the arm base's x axis to the right of someone facing the
    microwave)."""
    return _T(float(chair["out_m"]), float(chair["right_m"]), math.pi - math.radians(float(chair["yaw_deg"])))


def to_target(door, chair) -> np.ndarray:
    """The level 4x4 taking the door's arm-frame points (the chair where it stood when it was read) to where they
    are with the chair at `chair` (a placement): the door's front there."""
    M_now = microwave_in_arm(door["closed_handle"], door["closed_normal"])
    M_goal = np.linalg.inv(arm_in_microwave(chair))
    return M_goal @ np.linalg.inv(M_now)


def moved_door(door, M) -> dict:
    """The door with every point and direction through `M` (4x4, its level part): the chair drove so that
    arm-frame points before go to M @ p after. Heights, the door's opening and the rest are unchanged."""
    M = planar(M)
    out = dict(door)
    for k in POINT_KEYS:
        if door.get(k) is not None:
            p = np.asarray(door[k], float)
            out[k] = [*(M[:2, :2] @ p[:2] + M[:2, 3]).round(5).tolist(), *p[2:].tolist()]
    for k in VECTOR_KEYS:
        if door.get(k) is not None:
            v = np.asarray(door[k], float)
            out[k] = [*(M[:2, :2] @ v[:2]).round(6).tolist(), *v[2:].tolist()]
    return out


def tolerance(placement, holding):
    """The line-up's Tolerance for the close with this hand (close_placement.json)."""
    from ramms_ui_tools.parking import Tolerance

    t = placement[mode(holding)]["tolerance"]
    # exit: how far past the box a parked chair stays parked -- the sweep checked the close plans out to there
    return Tolerance(float(t["along_m"]), float(t["across_m"]), float(t["yaw_deg"]), float(t.get("exit", 1.5)))


def _arm_in_odom(door, T_base_arm) -> np.ndarray:
    """arm_mount in odom (level 4x4) when the door was read, from its chair_in_odom (base_link in odom)."""
    x, y, yaw = map(float, door[CHAIR_KEY])
    return _T(x, y, yaw) @ planar(T_base_arm)


def goal(door, holding, T_base_arm, placement=None):
    """base_link's goal in odom for the close with this hand (a ramms_ui_tools Pose2D): where this hand's placement
    puts the arm base, the microwave where the door has it with the chair where it stood when it was read."""
    from ramms_ui_tools.parking import Pose2D

    placement = placement or close_placement()
    M = to_target(door, placement[mode(holding)]["chair_in_microwave"])
    return Pose2D.from_matrix(_arm_in_odom(door, T_base_arm) @ np.linalg.inv(M) @ np.linalg.inv(planar(T_base_arm)))


def plan_refused(message) -> bool:
    """Whether a close's refusal is that it found no plan from where the chair stands (so the floor box can help; not
    a door too small to push on, which no drive changes)."""
    return NO_PLAN in str(message) and "door too small" not in str(message)


def offset_words(door, holding, placement=None) -> str:
    """Where the chair stands for the close against this hand's target, said (the log's line)."""
    from .placement import chair_in_microwave

    placement = placement or close_placement()
    now = chair_in_microwave(door["closed_handle"], door["closed_normal"])
    goal = placement[mode(holding)]["chair_in_microwave"]
    return (
        f"close line-up ({mode(holding)}): the arm base {now['out_m'] * 100:.0f} cm out, {now['right_m'] * 100:+.0f} cm"
        f" right, {now['yaw_deg']:+.1f} deg; target {goal['out_m'] * 100:.0f} cm out, {goal['right_m'] * 100:+.0f} cm"
        f" right, {goal['yaw_deg']:+.1f} deg"
    )
