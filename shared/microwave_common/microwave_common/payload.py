"""True-size brim, body and lid with level/sagging envelopes from PR 137."""

import numpy as np
from scipy.spatial.transform import Rotation

UP = np.array([0.0, 0.0, 1.0])
CONTAINER_RADIUS = 0.0843
CONTAINER_REACH = CONTAINER_RADIUS + 0.01 + 0.008 * np.cos(np.radians(15.0))

# The held container at true size (BasicRAMMPContainerHolder.STL and its lid), as (radius, bottom, top) from the
# brim's mid-plane, which the pads hold at the tool's height: the body under the brim, the brim, the lid.
CONTAINER_BELOW = 0.059  # m, the brim's mid-plane to the container's base (the box model's BOX_BELOW is 0.05)
CONTAINER_PARTS = ((0.0603, -CONTAINER_BELOW, -0.002), (CONTAINER_RADIUS, -0.002, 0.002), (0.0603, 0.002, 0.045))
# Held by the brim alone the container sags nose-down about the pads: 11.3 deg in the MuJoCo twin (2026-12-07; not
# measured on the robot). Both are checked: level, and sagging about a level axis SAG_PIVOT ahead of the tool frame.
SAG_DEG = 11.3
SAG_PIVOT = 0.02


def nose_down_deg(T):
    """How far (deg) the hand at tool pose T points below level."""
    return float(np.degrees(np.arcsin(np.clip(-T[2, 2], -1.0, 1.0))))


class Held:
    """The held container as bodies in the shared sim, level and sagging (CONTAINER_PARTS, SAG_DEG), for clearance
    checks. It is level (or sagging) with the hand as it is at `q_grasp`, and pitches with the hand from there (None:
    level whatever the hand's pitch). close() removes them; use it in a finally."""

    def __init__(self, model, q_grasp=None, motion=None):
        import pybullet as p

        self.model, self.bodies, self.motion = model, [], motion
        self.grasp_pitch = None if q_grasp is None else nose_down_deg(model.fk(q_grasp))
        cid = model.rb.physics_client_id
        for sag in (0.0, SAG_DEG):
            for radius, low, high in CONTAINER_PARTS:
                shape = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=high - low, physicsClientId=cid)
                self.bodies.append((p.createMultiBody(0, shape, physicsClientId=cid), (low + high) / 2, sag))

    def clearance(self, T, bodies, level_only=()):
        """(smallest distance, "container vs box") with the tool at pose T (4x4, arm_mount) to `bodies`; the level
        container also to `level_only` (the glass: a sagging one may brush it, and the lowering puts it there)."""
        import pybullet as p

        cid = self.model.rb.physics_client_id
        z = T[:3, 2]
        level = np.array([z[0], z[1], 0.0]) / np.linalg.norm(z[:2])
        pivot = T[:3, 3] + SAG_PIVOT * level
        pitched = 0.0 if self.grasp_pitch is None else nose_down_deg(T) - self.grasp_pitch
        best = (9.0, "")
        for body, mid, sag in self.bodies:
            # about the hand's level left: nose-down
            R = Rotation.from_rotvec(np.radians(sag + pitched) * np.cross(UP, level))
            centre = pivot + R.apply((CONTAINER_REACH - SAG_PIVOT) * level + mid * UP)
            pos, orn = self.motion._world_pose(self.model, centre, R.as_quat())
            p.resetBasePositionAndOrientation(body, pos, orn, physicsClientId=cid)
            for bid, name in [*bodies, *(() if sag else level_only)]:
                for pt in p.getClosestPoints(body, bid, self.motion.sim.CLEARANCE_QUERY_M, physicsClientId=cid):
                    if pt[8] < best[0]:
                        best = (float(pt[8]), f"the {'sagging ' if sag else ''}container vs {name}")
        return best

    def close(self):
        import pybullet as p

        for body, _, _ in self.bodies:
            p.removeBody(body, physicsClientId=self.model.rb.physics_client_id)
        self.bodies = []

    def extent(self, T):
        """Below/above tool over both level and sagging cylindrical hulls, at this hand pitch."""
        pitch = 0.0 if self.grasp_pitch is None else nose_down_deg(T) - self.grasp_pitch
        lows, highs = [], []
        for sag in (0.0, SAG_DEG):
            a = np.radians(sag + pitch)
            for radius, low, high in CONTAINER_PARTS:
                centre_z = -(CONTAINER_REACH - SAG_PIVOT) * np.sin(a) + (low + high) / 2 * np.cos(a)
                half_z = radius * abs(np.sin(a)) + (high - low) / 2 * abs(np.cos(a))
                lows.append(centre_z - half_z)
                highs.append(centre_z + half_z)
        return -min(lows), max(highs)
