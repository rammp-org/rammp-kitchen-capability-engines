"""The arm's forward kinematics and a local IK, from its own model (/arm/robot_description), in
numpy. cuRobo plans and checks every move; this only measures and shapes them: the wrist camera's
roll along a planned path (level.py) and the few-degree goals of the pan's twitches (twitch.py).

Adapted from fridge_hook's kinematics.Chain (the same chain read the same way), cut to what this
capability uses and without scipy. The chain runs from `arm_mount` (the planning frame) to
`arm_end_effector_link` (the driver's ee frame, where the wrist camera's TF hangs).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

JOINTS = [f"arm_joint_{i}" for i in range(1, 8)]
ROOT, TIP = "arm_mount", "arm_end_effector_link"
IK_ITERS = 80
IK_TOL_M, IK_TOL_RAD = 2e-4, 2e-3
IK_DAMP = 0.02  # damped least squares
IK_MAX_STEP_RAD = 0.1  # per iteration, per joint
LIMIT_MARGIN_RAD = 0.1  # cuRobo's joint_limit_margin_rad: a goal this close to a limit it refuses


def _floats(el, attr, default):
    return np.array([float(v) for v in (default if el is None else el.get(attr, default)).split()])


def rot_xyz(rpy) -> np.ndarray:
    """URDF rpy: extrinsic x, y, z."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rot_axis(axis, angles) -> np.ndarray:
    """(N, 3, 3) rotations by `angles` (N,) about the unit `axis` (Rodrigues)."""
    a = np.asarray(angles, dtype=float)
    k = np.asarray(axis, dtype=float)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    s, c = np.sin(a)[:, None, None], np.cos(a)[:, None, None]
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def rotvec(R) -> np.ndarray:
    """The rotation vector of rotation matrix R."""
    c = (np.trace(R) - 1.0) / 2.0
    angle = float(np.arccos(np.clip(c, -1.0, 1.0)))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-9:
        return 0.5 * v
    if np.pi - angle < 1e-6:  # half a turn: the axis from R + I
        w, V = np.linalg.eigh((R + np.eye(3)) / 2.0)
        return angle * V[:, int(np.argmax(w))]
    return angle * v / (2.0 * np.sin(angle))


class Chain:
    """FK of the URDF chain `root` -> `tip` over the joints `joints` (rad, in that order)."""

    def __init__(self, urdf_xml: str, root=ROOT, tip=TIP, joints=JOINTS):
        robot = ET.fromstring(urdf_xml)
        by_child = {j.find("child").get("link"): j for j in robot.findall("joint")}
        chain, link = [], tip
        while link != root:
            joint = by_child.get(link)
            if joint is None:
                raise ValueError(f"robot model: no joint chain from {root} to {tip} (at {link})")
            chain.append(joint)
            link = joint.find("parent").get("link")
        self.steps = []  # (fixed 4x4 origin, joint axis or None, index into `joints`)
        for joint in reversed(chain):
            origin = joint.find("origin")
            T = np.eye(4)
            T[:3, :3] = rot_xyz(_floats(origin, "rpy", "0 0 0"))
            T[:3, 3] = _floats(origin, "xyz", "0 0 0")
            kind = joint.get("type")
            if kind in ("revolute", "continuous"):
                axis = _floats(joint.find("axis"), "xyz", "1 0 0")
                self.steps.append((T, axis / np.linalg.norm(axis), joints.index(joint.get("name"))))
            elif kind == "fixed":
                self.steps.append((T, None, None))
            else:
                raise ValueError(f"robot model: joint {joint.get('name')} is {kind}")
        self.lower = np.full(len(joints), -np.inf)
        self.upper = np.full(len(joints), np.inf)
        for joint in robot.findall("joint"):
            if joint.get("name") in joints and joint.get("type") == "revolute":
                lim = joint.find("limit")
                k = joints.index(joint.get("name"))
                self.lower[k], self.upper[k] = float(lim.get("lower")), float(lim.get("upper"))

    def fk(self, qs) -> np.ndarray:
        """(N, 4, 4) tip poses in root for joint configurations `qs` ((N, 7) or (7,))."""
        qs = np.atleast_2d(np.asarray(qs, dtype=float))
        T = np.broadcast_to(np.eye(4), (len(qs), 4, 4)).copy()
        for origin, axis, k in self.steps:
            T = T @ origin
            if axis is not None:
                rot = np.broadcast_to(np.eye(4), (len(qs), 4, 4)).copy()
                rot[:, :3, :3] = rot_axis(axis, qs[:, k])
                T = T @ rot
        return T

    def jacobian(self, q, T_tip_pt=None) -> np.ndarray:
        """6 x 7 Jacobian (linear velocity, then angular velocity in root) of the point/frame
        T_tip_pt (default the tip) at joints `q`."""
        q = np.asarray(q, dtype=float)
        T = np.eye(4)
        axes, points, cols = [], [], []
        for origin, axis, k in self.steps:
            T = T @ origin
            if axis is not None:
                axes.append(T[:3, :3] @ axis)
                points.append(T[:3, 3].copy())
                cols.append(k)
                rot = np.eye(4)
                rot[:3, :3] = rot_axis(axis, [q[k]])[0]
                T = T @ rot
        if T_tip_pt is not None:
            T = T @ T_tip_pt
        J = np.zeros((6, len(q)))
        for z, p, k in zip(axes, points, cols, strict=True):
            J[:3, k] += np.cross(z, T[:3, 3] - p)
            J[3:, k] += z
        return J

    def ik(
        self,
        T_goal,
        q_seed,
        T_tip_pt=None,
        iters=IK_ITERS,
        weights=None,
        q_rest=None,
        rest_gain=0.0,
    ):
        """Joints putting frame T_tip_pt (on the tip; default the tip) at T_goal, continued from
        `q_seed` (a nearby configuration: its branch kept, the smallest change). (q, '') or
        (None, why). `weights` (7,): each joint's cost of moving (a weighted damped least squares:
        a heavy joint moves only as much as the goal needs); `q_rest`, `rest_gain` (one, or one per
        joint): the arm's one spare motion (the elbow's swivel) pulled toward q_rest, in the
        Jacobian's null space."""
        q = np.asarray(q_seed, dtype=float).copy()
        X = np.eye(4) if T_tip_pt is None else np.asarray(T_tip_pt, dtype=float)
        W_inv = np.diag(1.0 / np.asarray(weights, dtype=float)) if weights is not None else None
        gain = np.broadcast_to(np.asarray(rest_gain, dtype=float), q.shape)
        rest = None if q_rest is None or not np.any(gain > 0.0) else np.asarray(q_rest, dtype=float)
        for it in range(iters + 1):
            T = self.fk(q)[0] @ X
            e = np.r_[T_goal[:3, 3] - T[:3, 3], rotvec(T_goal[:3, :3] @ T[:3, :3].T)]
            if np.linalg.norm(e[:3]) < IK_TOL_M and np.linalg.norm(e[3:]) < IK_TOL_RAD:
                break
            if it == iters:
                return None, (
                    f"local IK did not converge ({1000 * np.linalg.norm(e[:3]):.1f} mm, "
                    f"{np.degrees(np.linalg.norm(e[3:])):.1f} deg off)"
                )
            J = self.jacobian(q, X)
            if W_inv is None and rest is None:
                step = J.T @ np.linalg.solve(J @ J.T + IK_DAMP**2 * np.eye(6), e)
            else:
                Wi = np.eye(len(q)) if W_inv is None else W_inv
                A = J @ Wi @ J.T
                step = Wi @ J.T @ np.linalg.solve(A + IK_DAMP**2 * np.eye(6), e)
                if (
                    rest is not None
                ):  # the exact null space (undamped): the pull never moves the tip
                    N = np.eye(len(q)) - Wi @ J.T @ np.linalg.pinv(A, rcond=1e-6) @ J
                    step = step + N @ (gain * (rest - q))
            q = q + np.clip(step, -IK_MAX_STEP_RAD, IK_MAX_STEP_RAD)
        near = (q < self.lower + LIMIT_MARGIN_RAD) | (q > self.upper - LIMIT_MARGIN_RAD)
        if near.any():
            k = int(np.argmax(near))
            return None, f"J{k + 1} at {np.degrees(q[k]):.0f} deg, near its limit"
        return q, ""
