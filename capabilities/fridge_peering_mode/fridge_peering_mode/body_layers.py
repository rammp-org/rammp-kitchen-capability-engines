"""The chair's seat and its user, as cuRobo plans around them, for checks the sim makes itself (the
approach's corridor check: approach.corridor, approach.fold_check, approach.corridor_back).

Where the boxes come from. cuRobo composes the robot's config layers into every world (RAMMP-CuRobo
planner.py: "Config layer seat: 18 boxes ..."). On gen_1_5 they are rammp-deployments'
december_2026/config/robots/gen_1_5/curobo/layer_mebot_{seat,person}.yaml, listed in that
directory's planner.yaml (`layers:`), which the planner reads through config/robots/current. The
planner serves no query for its world (RAMMP-CuRobo#75), so the files are copied into this package
by `make sync-chair` (chair/SOURCE records the commit), as door_common and place_container do.

The files are in arm_mount and UNPADDED: the planner grows every box by world_padding (0.02 m),
the `padding_assumed_m` each layer states. load_boxes() pads them the same way, so a box here is the
volume cuRobo keeps its arm's spheres out of. (gen_1_5's armrest is written 0.02 m smaller than the
pad measured on 12-01, so padded it is the true pad, [[-0.512, -0.060, 0.313], [-0.142, 0.045,
0.353]]: RAMMP-CuRobo#76.)

    load_boxes(layer_dir, layers)  the boxes, padded, in arm_mount: (name, centre, half extents)
    clear_of_body(joint_path, sim, margin_m)
                                   every waypoint's least distance from any arm link (the gripper
                                   open, its widest) to any box: (ok, min_dist, link, box)

The arm's base and shoulder links are not checked (door_common's rule): they can't leave where
they are, and the seat was carved around cuRobo's spheres of them, not these meshes, so they could
read as in a box at every joint state. The links from the half arm out, the bracelet and the
gripper are.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

LAYER_DIR = Path(__file__).parent / "chair"  # copied by `make sync-chair` (chair/SOURCE)
LAYERS = ("seat", "person")  # gen_1_5 planner.yaml `layers:` (platform: under_seat covers it)
QUERY_SLACK_M = 0.10  # distances are looked for this far past the margin (for the reported min)


class Box(NamedTuple):
    name: str  # "<layer>/<obstacle>"
    centre: tuple  # (x, y, z) m in arm_mount
    half: tuple  # half extents, padded, m


def load_boxes(layer_dir=None, layers=LAYERS) -> tuple:
    """The layers' boxes in arm_mount, each grown by its layer's padding_assumed_m (as cuRobo pads
    it). Raises (OSError, KeyError, ValueError) on a missing, unreadable or empty layer: no boxes
    must never mean no check."""
    import yaml

    d = LAYER_DIR if layer_dir is None else Path(layer_dir)
    boxes = []
    for layer in layers:
        data = yaml.safe_load((d / f"layer_mebot_{layer}.yaml").read_text())
        if data.get("meta", {}).get("frame", "arm_mount") != "arm_mount":
            raise ValueError(f"layer {layer}: frame {data['meta']['frame']!r}, not arm_mount")
        pad = float(data["meta"]["padding_assumed_m"])
        obstacles = data.get("obstacles") or []
        if not obstacles:
            raise ValueError(f"layer {layer} in {d} has no boxes")
        for o in obstacles:
            half = tuple(float(v) / 2 + pad for v in o["dims"])
            boxes.append(Box(f"{layer}/{o['name']}", tuple(float(v) for v in o["position"]), half))
    return tuple(boxes)


def source(layer_dir=None) -> str:
    """Where the copied layers came from (chair/SOURCE: repo@commit:path), for the log."""
    d = LAYER_DIR if layer_dir is None else Path(layer_dir)
    try:
        return (d / "SOURCE").read_text().strip()
    except OSError:
        return f"{d} (no SOURCE)"


_DEFAULT: tuple | None = None
_BODIES: dict = {}  # (physics client, robot, boxes) -> [(body id, box name)]


def _default_boxes() -> tuple:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = load_boxes()
    return _DEFAULT


def _bodies(scene, rb, boxes):
    """The boxes as static bodies in the sim, made once per physics client (the arm's base pose is
    arm_mount, so a box goes where scene.robot_base_pose puts it)."""
    import pybullet as pb

    key = (rb.physics_client_id, rb.robot_id, boxes)
    if key not in _BODIES:
        c, base = rb.physics_client_id, scene.robot_base_pose
        made = []
        for b in boxes:
            pos, orn = pb.multiplyTransforms(
                list(base.position), list(base.orientation), list(b.centre), [0, 0, 0, 1]
            )
            shape = pb.createCollisionShape(
                pb.GEOM_BOX, halfExtents=list(b.half), physicsClientId=c
            )
            body = pb.createMultiBody(
                0, shape, basePosition=pos, baseOrientation=orn, physicsClientId=c
            )
            made.append((body, b.name))
        _BODIES[key] = made
    return _BODIES[key]


def forget(sim_pair=None) -> None:
    """Drop the bodies made in `sim_pair`'s client (all clients if None): after
    sim.reset_for_tests() or before the sim is rebuilt."""
    import pybullet as pb

    for key in list(_BODIES):
        if sim_pair is None or key[0] == sim_pair[1].physics_client_id:
            for body, _ in _BODIES.pop(key):
                try:
                    pb.removeBody(body, physicsClientId=key[0])
                except Exception:  # noqa: BLE001 -- the client may be gone
                    pass


def clear_of_body(joint_path, sim, margin_m: float, boxes=None):
    """(ok, min_dist, link, box) over every waypoint of `joint_path` (arm joints, rad, one row per
    waypoint): the least distance from any arm link past the shoulder (the gripper open) to any of
    the padded seat and person boxes. ok: min_dist >= margin_m. `sim` is (scene, rb), as
    capability_engine.sim.make_sim() returns it. min_dist is negative inside a box; math.inf (link
    and box "") when nothing is within margin_m + QUERY_SLACK_M. The arm is left at the last
    waypoint."""
    import pybullet as pb

    from capability_engine import sim as cs

    scene, rb = sim
    boxes = _default_boxes() if boxes is None else tuple(boxes)
    bodies = _bodies(scene, rb, boxes)
    c, robot = rb.physics_client_id, rb.robot_id
    fixed = {-1, *range(cs.ARM[0] + 1)}  # the root, the links before joint 1, the shoulder
    for jj in cs.FINGER_JOINTS:
        pb.resetJointState(robot, jj, cs.FINGERTIP_OPEN_RAD, physicsClientId=c)
    query = float(margin_m) + QUERY_SLACK_M
    best, link_i, where = math.inf, None, ""
    for q in np.atleast_2d(np.asarray(joint_path, dtype=float)):
        for j, jj in enumerate(cs.ARM):
            pb.resetJointState(robot, jj, float(q[j]), physicsClientId=c)
        for body, name in bodies:
            for pt in pb.getClosestPoints(robot, body, query, physicsClientId=c):
                if pt[3] not in fixed and pt[8] < best:
                    best, link_i, where = float(pt[8]), pt[3], name
    link = "" if link_i is None else pb.getJointInfo(robot, link_i, physicsClientId=c)[12].decode()
    return best >= margin_m, best, link, where
