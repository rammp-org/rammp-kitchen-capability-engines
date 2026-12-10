"""The swing's door checks on the CPU: cuRobo's own collision test, made here against the door where it is.

A pull holding the handle (the hook's and the side grasp's swings) is one leg along the door, solved by local IK
(planning.Planner._along). cuRobo checks that leg against the cabinet, the chair's layers, the arm itself and the joint
limits, and the door turns with the hand, so no one world holds it: each stretch of the swing is also checked against
the door where it is then (planning.Planner._check_segments, side_grasp.swing_worlds). Asked of cuRobo, that is a world
push and a blend request for every stretch, 40-60 of them an open.

`SEGMENT_CHECKS = "local"` makes those per-stretch checks here, with the planner's own collision model:

- the arm: the collision spheres of the deployed robot config (planner_sweep_config's robot file), each grown by its
  collision_sphere_buffer, on the URDF the arm publishes, the gripper locked where cuRobo locks it (lock_joints, its
  mimic joints with it);
- the world: the stretch's boxes (and PlannerWorld.extra), plus the planner config's chair and occupant layers, each
  grown by world_padding on every side, as cuRobo composes them;
- the test cuRobo's feasibility check makes (RAMMP-CuRobo world.sphere_box_penetration): a sphere collides when its
  radius exceeds its centre's signed distance to the box;
- the states: the same timed states, dt 0.02 s, that a cuRobo check of the stretch would be sent.

The leg's own cuRobo check and the join that sends the motion are unchanged: they still check every state against the
cabinet, the chair, the arm itself, the joint limits and the speed limits. Only the door's moving slab is checked here.
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

from . import door_sweep
from .kinematics import JOINTS, ROOT

DEFAULT_WORLD_PADDING_M = 0.02  # RAMMP-CuRobo's planner default (config.py PLANNER_DEFAULTS)


def _floats(el, attr, default):
    return np.array([float(v) for v in (el.get(attr, default) if el is not None else default).split()])


def _rpy_matrix(rpy):
    """URDF / ROS fixed-axis roll, pitch, yaw (rad) -> rotation matrix (Rz Ry Rx)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _axis_rotations(axis, angles):
    """Rotations (N, 3, 3) about unit `axis` by `angles` (N,) (Rodrigues)."""
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    s, c = np.sin(angles)[:, None, None], np.cos(angles)[:, None, None]
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


class ArmSpheres:
    """The planner's collision spheres of the arm, posed for many joint states at once."""

    def __init__(self, planner_config, urdf):
        path = Path(planner_config)
        planner = yaml.safe_load(path.read_text())
        self.padding = float((planner.get("planner") or {}).get("world_padding", DEFAULT_WORLD_PADDING_M))
        if not math.isfinite(self.padding) or self.padding < 0:
            raise ValueError("invalid planner world_padding")
        robot_path = path.parent / planner["robot"]
        kin = yaml.safe_load(robot_path.read_text())["robot_cfg"]["kinematics"]
        if kin["base_link"] != ROOT:
            raise ValueError(f"the planner's robot model starts at {kin['base_link']}, not {ROOT}")
        buffer = float(kin.get("collision_sphere_buffer", 0.0))
        groups = kin["collision_spheres"]
        if isinstance(groups, str):
            groups = yaml.safe_load((robot_path.parent / groups).read_text())["collision_spheres"]
        locked = {name: float(v) for name, v in (kin.get("lock_joints") or {}).items()}
        robot = ET.fromstring(urdf)
        by_child = {j.find("child").get("link"): j for j in robot.findall("joint")}
        self.joints = {}  # child link -> (parent link, origin rotation, origin offset, axis, arm joint index, angle)
        self.links = []  # (link name, sphere centres (S, 3), radii (S,)), in collision_link_names order
        for link in kin["collision_link_names"]:
            spheres = groups.get(link) or []
            centres = np.array([s["center"] for s in spheres], float).reshape(-1, 3)
            radii = np.array([s["radius"] for s in spheres], float) + buffer
            keep = radii > buffer  # cuRobo's disabled spheres have radius <= 0
            if not keep.any():
                continue
            name = link
            while name != ROOT and name not in self.joints:
                joint = by_child.get(name)
                if joint is None:
                    raise ValueError(f"robot model: no joint chain from {ROOT} to {link}")
                origin = joint.find("origin")
                Ro = _rpy_matrix(_floats(origin, "rpy", "0 0 0"))
                po = _floats(origin, "xyz", "0 0 0")
                kind = joint.get("type")
                axis, index, angle = None, None, 0.0
                if kind in ("revolute", "continuous"):
                    axis = _floats(joint.find("axis"), "xyz", "1 0 0")
                    axis = axis / np.linalg.norm(axis)
                    jname, scale, offset = joint.get("name"), 1.0, 0.0
                    mimic = joint.find("mimic")
                    if mimic is not None:
                        jname = mimic.get("joint")
                        scale, offset = float(mimic.get("multiplier", "1")), float(mimic.get("offset", "0"))
                    if jname in JOINTS:
                        if mimic is not None:
                            raise ValueError(f"robot model: {joint.get('name')} mimics an arm joint")
                        index = JOINTS.index(jname)
                    elif jname in locked:
                        angle = scale * locked[jname] + offset
                    else:
                        raise ValueError(f"robot model: joint {joint.get('name')} is neither an arm joint nor locked")
                elif kind != "fixed":
                    raise ValueError(f"robot model: unsupported joint type {kind}")
                parent = joint.find("parent").get("link")
                self.joints[name] = (parent, Ro, po, axis, index, angle)
                name = parent
            self.links.append((link, centres[keep], radii[keep]))
        self.radii = np.concatenate([r for _, _, r in self.links])
        self.names = np.array([link for link, _, r in self.links for _ in r])

    def _frame(self, link, qs, frames):
        """The frame (rotations (N, 3, 3), origins (N, 3)) of `link` for joint states `qs`, each link's computed once
        (`frames`)."""
        if link in frames:
            return frames[link]
        if link == ROOT:
            n = len(qs)
            frames[link] = (np.broadcast_to(np.eye(3), (n, 3, 3)), np.zeros((n, 3)))
            return frames[link]
        parent, Ro, po, axis, index, angle = self.joints[link]
        Rw, pw = self._frame(parent, qs, frames)
        pw = pw + Rw @ po
        Rw = Rw @ Ro
        if axis is not None:
            Rw = Rw @ _axis_rotations(axis, qs[:, index] if index is not None else np.full(len(qs), angle))
        frames[link] = (Rw, pw)
        return frames[link]

    def spheres(self, qs):
        """Sphere centres and radii (buffer included) for joint states `qs` (N, 7): ((N, S, 3), (S,), link names
        (S,))."""
        qs = np.atleast_2d(np.asarray(qs, float))
        frames = {}
        centres = []
        for link, c, _ in self.links:
            Rw, pw = self._frame(link, qs, frames)
            centres.append(pw[:, None, :] + np.matmul(Rw, c.T).transpose(0, 2, 1))
        return np.concatenate(centres, axis=1), self.radii, self.names


def padded_boxes(boxes, padding):
    """Boxes ({name, position, rpy_deg, dims}) as cuRobo holds them: (names, centres (M, 3), rotations (M, 3, 3) box ->
    arm_mount, half extents (M, 3) grown by `padding` on every side)."""
    names = [b["name"] for b in boxes]
    centres = np.array([b["position"] for b in boxes], float).reshape(-1, 3)
    rots = np.array([_rpy_matrix(np.radians(b.get("rpy_deg", (0.0, 0.0, 0.0)))) for b in boxes]).reshape(-1, 3, 3)
    half = np.array([b["dims"] for b in boxes], float).reshape(-1, 3) / 2 + padding
    return names, centres, rots, half


def penetration(points, radii, boxes):
    """Depth (N, S, M) each sphere reaches into each padded box (> 0: collides): radius minus the centre's signed
    distance to the box, RAMMP-CuRobo's sphere_box_penetration. `points` (N, S, 3), `radii` (S,)."""
    n, s_, _ = points.shape
    return _depth_flat(points.reshape(-1, 3), np.tile(radii, n), boxes).reshape(n, s_, -1)


def _depth_flat(points, radii, boxes):
    """penetration() for flat `points` (K, 3) with `radii` (K,): (K, M). A sphere further from a box than its
    world-aligned bounds reach gets a depth below 0 without the exact test (it cannot collide)."""
    _, centres, rots, half = boxes
    out = np.full((len(points), len(centres)), -np.inf)
    if not len(centres) or not len(points):
        return out
    reach = np.abs(rots) @ half[:, :, None]  # (M, 3, 1): each padded box's half extents along arm_mount's axes
    r_max = float(radii.max())
    for m in range(len(centres)):
        near = np.all(np.abs(points - centres[m]) <= reach[m, :, 0] + r_max, axis=1)
        if not near.any():
            continue
        local = (points[near] - centres[m]) @ rots[m]  # R^T (p - c) as row vectors
        q = np.abs(local) - half[m]
        sd = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
        out[near, m] = radii[near] - sd
    return out


class DoorChecks:
    """The per-stretch door checks of a swing (Planner._check_segments with SEGMENT_CHECKS "local")."""

    def __init__(self, planner_config, urdf):
        self.arm = ArmSpheres(planner_config, urdf)
        layers, _ = door_sweep.deployment_boxes(planner_config)
        self.layers = layers
        self._layers = padded_boxes(layers, self.arm.padding)
        self.checks = 0
        self.states = 0

    def first_hit(self, qs, obstacles):
        """The first of joint states `qs` (N, 7) that collides with `obstacles` (the stretch's boxes, unpadded) or the
        chair's layers: (state index, link, box name, depth m), or None when every state is clear."""
        hit = self.first_hit_stretches([(qs, obstacles)])
        return None if hit is None else hit[1:]

    def first_hit_stretches(self, stretches):
        """`stretches`: [(joint states (n_i, 7), that stretch's boxes, unpadded)], in order. The first stretch with a
        state that collides with its boxes or the chair's layers: (stretch index, state index in it, link, box name,
        depth m); None when all are clear. One forward pass for every state of every stretch."""
        if not stretches:
            return None
        qs = [np.atleast_2d(np.asarray(q, float)) for q, _ in stretches]
        sizes = [len(q) for q in qs]
        self.checks += len(stretches)
        self.states += sum(sizes)
        points, radii, links = self.arm.spheres(np.vstack(qs))
        n_s = len(radii)
        flat = points.reshape(-1, 3)
        rad = np.tile(radii, len(points))
        layer_depth = _depth_flat(flat, rad, self._layers).reshape(len(points), n_s, -1)
        start = 0
        for i, ((_, obstacles), n) in enumerate(zip(stretches, sizes, strict=True)):
            boxes = padded_boxes(list(obstacles), self.arm.padding)
            sl = slice(start * n_s, (start + n) * n_s)
            own = _depth_flat(flat[sl], rad[sl], boxes).reshape(n, n_s, -1)
            depth = np.concatenate([own, layer_depth[start : start + n]], axis=2)
            names = boxes[0] + self._layers[0]
            hit = (depth > 0.0).any(axis=(1, 2))
            if hit.any():
                k = int(np.argmax(hit))
                s_, m = np.unravel_index(int(np.argmax(depth[k])), depth[k].shape)
                return i, k, str(links[s_]), names[m], float(depth[k, s_, m])
            start += n
        return None
