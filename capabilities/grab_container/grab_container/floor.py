"""The grab's hard floor: no move takes the hand under it, nor the arm where the table is.

The table is not modelled: cuRobo's world has only the chair, its user and the ground, so its paths may dip through
the table (gen_1_5 2026-12-09: home -> view, into the table). Instead every path is checked, sample by sample, on the
driver's own arm model, before it runs. The floor's height:
  - until the wrist camera has found the brim: the middle of the container the scene camera sees, which stands on the
    table;
  - from then on: the lowest point the hand has at the pick-up itself. The pick-up is the lowest it ever goes.
What may not go under it: the hand (the gripper and the wrist it turns on) anywhere in front, HAND_X_MIN_M and out;
the rest of the arm from ARM_BEFORE_M in front of the container's middle and out. Nearer than that an ordinary grab
drops the elbow below the table's height in front of the table (up to 0.38 m nearer than the container, 2026-12-09).
"""

import numpy as np
import pybullet as p
from capability_engine import sim
from scipy.spatial.transform import Rotation

HAND_X_MIN_M = 0.30  # m, arm_mount x: the chair's seat and legs end at 0.26-0.28, so no table is nearer
ARM_BEFORE_M = 0.20  # m: the container stands on the table, its base starting 0.06 m nearer than its middle
# links that are not the hand: below the floor's height only where no table is
ARM_LINKS = ("arm_half_arm_1_link", "arm_half_arm_2_link", "arm_forearm_link", "arm_spherical_wrist_1_link")
FIXED_LINKS = ("base", "arm_base_link", "arm_shoulder_link")  # beside the chair: not checked
TOL_M = 0.003  # m: below the floor by this much is still on it (model and tracking noise)
STEP_DEG = 2.0  # the samples' joints at most this far apart
FINGER_FULL_RAD = 0.8  # the knuckle's travel: gripper position 1.0
# the held container under the hand (m): its base's radius, and its base's middle from the tool point, along the
# hand's level heading and down
BASE_RADIUS_M = 0.0603
BASE_AHEAD_M = 0.102
BASE_BELOW_M = 0.059
_PLANE_Z = -2.0

_plane = None  # (the sim's client, the plane's body)


class TooLow(Exception):
    """A path that goes under the floor; nothing was commanded."""


def _sim():
    """The process's arm model and a level plane far under it (made once)."""
    global _plane
    scene, rb = sim.make_sim()
    cid = rb.physics_client_id
    if _plane is None or _plane[0] != cid:
        shape = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=cid)
        _plane = (cid, p.createMultiBody(0, shape, basePosition=[0, 0, _PLANE_Z], physicsClientId=cid))
    return scene, rb, _plane[1]


def _link(rid, cid, j):
    return p.getJointInfo(rid, j, physicsClientId=cid)[12].decode() if j >= 0 else "base"


def _pose(rb, q, gripper):
    cid = rb.physics_client_id
    for j, jj in enumerate(sim.ARM):
        p.resetJointState(rb.robot_id, jj, float(q[j]), physicsClientId=cid)
    for jj in sim.FINGER_JOINTS:
        angle = sim.FINGER_CLOSE_SIGN[jj] * float(gripper) * FINGER_FULL_RAD
        p.resetJointState(rb.robot_id, jj, angle, physicsClientId=cid)


def hand_low(q, gripper):
    """(height, link) of the hand's lowest point in front at joints q, the gripper at `gripper` (0 open .. 1 closed):
    (inf, "") when none of it is in front."""
    scene, rb, plane = _sim()
    cid, base = rb.physics_client_id, scene.robot_base_pose
    _pose(rb, q, gripper)
    back = p.invertTransform(base.position, base.orientation)
    best = (np.inf, "")
    for pt in p.getClosestPoints(rb.robot_id, plane, 6.0, physicsClientId=cid):
        link = _link(rb.robot_id, cid, pt[3])
        if link in ARM_LINKS or link in FIXED_LINKS:
            continue
        at = p.multiplyTransforms(*back, pt[5], [0, 0, 0, 1])[0]
        if at[0] >= HAND_X_MIN_M and at[2] < best[0]:
            best = (float(at[2]), link)
    return best


def held_points(R_grasp):
    """The held container's base, in the hand's frame, from the hand's rotation at the grasp (the container level)."""
    R = np.asarray(R_grasp, dtype=float)
    ahead = np.array([R[0, 2], R[1, 2], 0.0])
    ahead /= np.linalg.norm(ahead)
    a = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
    ring = BASE_RADIUS_M * np.column_stack([np.cos(a), np.sin(a), np.zeros(16)])
    return (ring + BASE_AHEAD_M * ahead - [0.0, 0.0, BASE_BELOW_M]) @ R


class Floor:
    """The floor at height `z` (m, arm_mount), for a container whose middle is at `container` (x, y, z). Use it in a
    `with` block."""

    def __init__(self, z, container):
        self.z, self.x = float(z), float(container[0]) - ARM_BEFORE_M
        self._slab = None

    def __enter__(self):
        scene, rb, _ = _sim()
        cid, base = rb.physics_client_id, scene.robot_base_pose
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[1.0, 2.0, 0.5], physicsClientId=cid)
        at = p.multiplyTransforms(base.position, base.orientation, [self.x + 1.0, 0.0, self.z - 0.5], [0, 0, 0, 1])
        self._slab = (cid, p.createMultiBody(0, shape, -1, at[0], at[1], physicsClientId=cid))
        return self

    def __exit__(self, *_):
        p.removeBody(self._slab[1], physicsClientId=self._slab[0])
        self._slab = None
        return False

    def low(self, q, gripper, held=None):
        """(height, what) of the lowest point at joints q of what must stay over the floor: the hand, the held
        container (held_points) and, where the table is, the arm."""
        best = hand_low(q, gripper)
        scene, rb, _ = _sim()
        cid = rb.physics_client_id
        for pt in p.getClosestPoints(rb.robot_id, self._slab[1], 0.05, physicsClientId=cid):
            if _link(rb.robot_id, cid, pt[3]) in ARM_LINKS:
                best = min(best, (self.z + float(pt[8]), "the arm"))
        if held is not None:
            pos, quat = sim.tool_pose(scene, rb, q)
            pts = np.asarray(pos) + np.asarray(held) @ Rotation.from_quat(quat).as_matrix().T
            pts = pts[pts[:, 0] >= HAND_X_MIN_M]
            if len(pts):
                best = min(best, (float(pts[:, 2].min()), "the container"))
        return best

    def check(self, qs, gripper, what, held=None):
        """The lowest height on the joint path `qs`; TooLow when it goes under the floor. A path that starts under it
        may only rise until it is over it."""
        least, highest = np.inf, None
        for q in _dense(qs):
            z, link = self.low(q, gripper, held)
            least = min(least, z)
            highest = z if highest is None else highest
            if z < min(self.z, highest) - TOL_M:
                raise TooLow(
                    f"{what} would take {_name(link)} down to {z * 100:.0f} cm, under the {self.z * 100:.0f} cm it may "
                    "go (the table)"
                )
            highest = max(highest, z)
        return least


def _dense(qs):
    qs = [np.asarray(q, dtype=float) for q in qs]
    out = [qs[0]]
    for a, b in zip(qs[:-1], qs[1:], strict=True):
        n = max(1, int(np.ceil(np.degrees(np.max(np.abs(b - a))) / STEP_DEG)))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return out


def _name(link):
    if "robotiq" in link:
        return "the gripper"
    return link if link.startswith("the ") else "the arm"


class Watch:
    """For a `with` block: a move the driver plans itself (go_to_preset), so one that can't be checked first, is
    cancelled as soon as the measured arm is under `floor` (a Floor, in its own `with`) and going down. `why`: what
    stopped it, or ""."""

    def __init__(self, arm, floor, gripper, held=None):
        self.arm, self.floor, self.gripper, self.held, self.why, self._highest = arm, floor, gripper, held, "", None

    def _under(self):
        # joint_states(), not raw_joints(): it raises on stale state, which ends the move
        z, link = self.floor.low(self.arm.joint_states().position, self.gripper, self.held)
        highest = z if self._highest is None else self._highest
        self._highest = max(highest, z)
        if z < min(self.floor.z, highest) - TOL_M:
            self.why = (
                f"{_name(link)} was down to {z * 100:.0f} cm, under the {self.floor.z * 100:.0f} cm it may go "
                "(the table)"
            )
            return True
        return False

    def __enter__(self):
        run = self.arm._run_goal

        def watched(*args, **kwargs):
            if kwargs.get("monitor") is None:
                kwargs["monitor"] = self._under  # polled while the goal runs; True cancels it
            return run(*args, **kwargs)

        self.arm._run_goal = watched
        return self

    def __exit__(self, *_):
        del self.arm._run_goal  # the class's own again
        return False
