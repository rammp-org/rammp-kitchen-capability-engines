"""The arm's forward kinematics, from its own model (/arm/robot_description), in numpy: where a planned configuration
puts the tool, for the grasp view to draw cuRobo's plans (grasp_view.GraspView.watch_arm).

A copy of the FK part of the microwave door opener's kinematics (capabilities/microwave/microwave/kinematics.py:
Chain's __init__ and poses, without its limits, Jacobians and IK), so this package needs no other capability's. The
chain is read from the URDF the driver publishes, from `arm_mount` (the planning frame) to `arm_tool_frame` (cuRobo's
ee_link, self.arm's tool frame).
"""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as R

JOINTS = [f"arm_joint_{i}" for i in range(1, 8)]
ROOT, TIP = "arm_mount", "arm_tool_frame"


def _floats(el, attr, default):
    return np.array([float(v) for v in (default if el is None else el.get(attr, default)).split()])


class Chain:
    """FK of the URDF chain `root` -> `tip` over the joints `joints` (rad, in that order)."""

    def __init__(self, urdf_xml, root=ROOT, tip=TIP, joints=JOINTS):
        robot = ET.fromstring(urdf_xml)
        by_child = {j.find("child").get("link"): j for j in robot.findall("joint")}
        chain, link = [], tip
        while link != root:
            joint = by_child.get(link)
            if joint is None:
                raise ValueError(f"robot model: no joint chain from {root} to {tip} (stuck at {link})")
            chain.append(joint)
            link = joint.find("parent").get("link")
        self.steps = []  # (fixed 4x4 origin, joint axis or None, index into `joints`)
        for joint in reversed(chain):
            origin = joint.find("origin")
            T = np.eye(4)
            T[:3, :3] = R.from_euler("xyz", _floats(origin, "rpy", "0 0 0")).as_matrix()
            T[:3, 3] = _floats(origin, "xyz", "0 0 0")
            kind = joint.get("type")
            if kind in ("revolute", "continuous"):
                axis = _floats(joint.find("axis"), "xyz", "1 0 0")
                self.steps.append((T, axis / np.linalg.norm(axis), joints.index(joint.get("name"))))
            elif kind == "fixed":
                self.steps.append((T, None, None))
            else:
                raise ValueError(f"robot model: joint {joint.get('name')} is {kind}, not revolute/fixed")

    def poses(self, qs):
        """Tool poses for joint configurations `qs` ((N, 7) or (7,)): (positions (N, 3), quaternions xyzw (N, 4))."""
        qs = np.atleast_2d(np.asarray(qs, float))
        T = np.broadcast_to(np.eye(4), (len(qs), 4, 4)).copy()
        for origin, axis, k in self.steps:
            T = T @ origin
            if axis is not None:
                rot = np.broadcast_to(np.eye(4), (len(qs), 4, 4)).copy()
                rot[:, :3, :3] = R.from_rotvec(axis[None, :] * qs[:, k : k + 1]).as_matrix()
                T = T @ rot
        return T[:, :3, 3], R.from_matrix(T[:, :3, :3]).as_quat()

    def positions(self, qs):
        """Tool positions (N, 3), arm_mount, for joint configurations `qs` ((N, 7) or (7,)): the grasp view's fk."""
        return self.poses(qs)[0]
