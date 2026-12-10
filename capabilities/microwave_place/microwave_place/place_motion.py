"""The place: over to the opening, in, down onto the glass, let go, out and home, in arm_mount.

Straight moves only, planned here (Model's IK), no cuRobo: search_place tries the hand's headings and reaches, and the
first whose every leg passes every check runs. Each leg is checked on the arm model against the oven as the fit has it,
what is left of where the arm starts (left_wall), and the chair and its user, with the held container at true size
(microwave_common). run_place runs over, in and down as one streamed motion until the container touches the glass, lets
go, and streams out; only the way home from there is cuRobo's. take_out uses the arm model, the straight lines and the
impedance helpers.
"""

import sys
import time
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import rammp_arm
from capability_engine import sim
from capability_engine.arm import IMPEDANCE, LATEST_WINS, POSITION, SUCCESSFUL
from capability_engine.driver_state import ArmError
from microwave_common import planner as shared_planner
from microwave_common.payload import CONTAINER_BELOW, nose_down_deg
from microwave_common.payload import Held as SharedHeld
from rammp_arm import CONTINUOUS, JOINTS, _unwrap_from
from scipy.spatial.transform import Rotation

from . import dock_zone, microwave_detection

# --- the container and how it is held ---
# grab_container (grasp.py) pinches the brim with the hand pitched GRASP_PITCH_DEG down (90 - its
# APPROACH_TILT_DEG), the tool frame GRASP_DEPTH along the approach and GRASP_SETBACK level short of the brim's
# outer edge, the container level; the container turns with the hand after.
CONTAINER_RADIUS = 0.0843  # m, the brim's outer radius (grab_container RING_RADIUS_M: the 17 cm tupperware)
GRASP_PITCH_DEG = 15.0
GRASP_DEPTH = 0.008  # m (grab_container GRASP_DEPTH_M, -0.008: short of the edge)
GRASP_SETBACK = 0.01  # m (grab_container GRASP_SETBACK_M)
# m, the closed fingertips past the tool frame (2F-85; not ruler-measured): the gripper alone, so the
# sensor puck, which moves the tool frame, doesn't change it (was FLANGE_TO_TIP 0.17955 = 0.120 + this)
TIP_PAST_TOOL = 0.05955
# --- the motion ---
PATH_STEP = 0.002  # m, between the line's joint waypoints
# rad: IK answers stay this far inside each joint limit -- cuRobo's (and the driver's) margin, which
# refuses a goal any closer, plus 0.02 of slack: the solver pins a joint ON its bound, and at exactly
# the margin the driver refused it (place_container, flatbot 2026-11-12).
LIMIT_MARGIN = sim.JOINT_LIMIT_MARGIN_RAD + 0.02
RETREAT_STEP = 0.004  # m, plan_line's default step between joint waypoints
# --- checks ---
IK_TOL = 0.005  # m
IK_ROT_TOL_DEG = 1.0
UP = np.array([0.0, 0.0, 1.0])


class Refused(Exception):
    """A plan or check that does not hold: nothing more is commanded."""


def wrap(rad):
    return (np.asarray(rad) + np.pi) % (2 * np.pi) - np.pi


def wrap_deg(rad):
    """Angle difference in radians -> degrees in [-180, 180)."""
    return np.degrees(wrap(rad))


CONTAINER_REACH = CONTAINER_RADIUS + GRASP_SETBACK + GRASP_DEPTH * np.cos(np.radians(GRASP_PITCH_DEG))  # m, level


def container_in_hand(R):
    """The held container with the hand at orientation R (arm_mount): (its box's centre from the tool frame, its
    up axis, its level heading), all in arm_mount. The container is level (up = world up, 10 cm tall), its
    centre CONTAINER_REACH ahead of the tool frame along the hand's level heading, at the brim's height (the
    tool's) plus half of BOX_ABOVE - BOX_BELOW."""
    z = R[:, 2]
    level = np.array([z[0], z[1], 0.0]) / np.linalg.norm(z[:2])
    centre = CONTAINER_REACH * level + 0.5 * (BOX_ABOVE - BOX_BELOW) * UP
    return centre, UP.copy(), level


def container_reach(R):
    """How far (m, level) the container's centre is ahead of the tool frame with the hand at R."""
    return float(np.linalg.norm(container_in_hand(R)[0][:2]))


class Model:
    """FK and IK of the arm on the process's shared sim copy (capability_engine.sim: the driver's
    model, rooted at arm_mount). fk() gives 4x4 poses in arm_mount of the tool frame (the sim's ee
    link, arm_tool_frame), the flange or the fingertips."""

    def __init__(self, tip_past_tool=TIP_PAST_TOOL):
        import pybullet as p

        self.scene, self.rb = sim.make_sim()
        self.tip_past_tool = float(tip_past_tool)
        info = [p.getJointInfo(self.rb.robot_id, j, physicsClientId=self.rb.physics_client_id) for j in sim.ARM]
        # (lower, upper) in rad; continuous joints come back as lower > upper
        self.limits = [(float(i[8]), float(i[9])) for i in info]
        cid, rid = self.rb.physics_client_id, self.rb.robot_id
        # calculateJacobian takes every movable joint (in index order); the arm's columns among them
        self._movable = [
            j
            for j in range(p.getNumJoints(rid, physicsClientId=cid))
            if p.getJointInfo(rid, j, physicsClientId=cid)[2] != p.JOINT_FIXED
        ]
        self._arm_cols = [self._movable.index(j) for j in sim.ARM]
        base = self.scene.robot_base_pose
        self._R_base_inv = Rotation.from_quat(base.orientation).inv().as_matrix()
        self._chain = None  # _build_chain's, on first use
        self.checkpoint = lambda: None  # called by every IK: raises to end a search

    def jacobian(self, q):
        """(3x7 linear, 3x7 angular) Jacobian of the tool frame at arm joints q, in arm_mount (PyBullet's)."""
        import pybullet as p

        cid, rid = self.rb.physics_client_id, self.rb.robot_id
        self.fk(q)  # sets the arm joints
        qa = [float(p.getJointState(rid, j, physicsClientId=cid)[0]) for j in self._movable]
        zero = [0.0] * len(qa)
        lin, ang = p.calculateJacobian(
            rid, self.rb.end_effector_id, [0.0, 0.0, 0.0], qa, zero, zero, physicsClientId=cid
        )
        lin, ang = np.asarray(lin)[:, self._arm_cols], np.asarray(ang)[:, self._arm_cols]
        return self._R_base_inv @ lin, self._R_base_inv @ ang

    def fk(self, q, link="tool"):
        pos, quat = sim.tool_pose(self.scene, self.rb, q)
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(quat).as_matrix()
        T[:3, 3] = pos
        offset = {"tool": 0.0, "flange": -rammp_arm.TOOL_Z, "tip": self.tip_past_tool}[link]
        T[:3, 3] += offset * T[:3, 2]
        return T

    def limit_violations(self, q):
        bad = []
        for i, (v, (lo, hi)) in enumerate(zip(q, self.limits, strict=True)):
            if lo < hi and not (lo + LIMIT_MARGIN <= v <= hi - LIMIT_MARGIN):
                bad.append(
                    f"J{i + 1} {np.degrees(v):.0f} deg (limit {np.degrees(lo):.0f}..{np.degrees(hi):.0f}, "
                    f"kept {np.degrees(LIMIT_MARGIN):.0f} deg inside)"
                )
        return bad

    def _build_chain(self):
        """The arm as a product of exponentials (each joint's axis and a point on it at joints zero, the tool's pose
        there), read once from the sim copy: FK and Jacobian for many joint vectors at once (kinematics), without
        PyBullet calls. Compared with the sim's FK at random joints; they must agree."""
        import pybullet as p

        cid, rid = self.rb.physics_client_id, self.rb.robot_id
        T0 = self.fk(np.zeros(7))
        base = np.asarray(self.scene.robot_base_pose.position, dtype=float)
        axes, points = [], []
        for j in sim.ARM:
            state = p.getLinkState(rid, j, computeForwardKinematics=True, physicsClientId=cid)
            R = self._R_base_inv @ Rotation.from_quat(state[1]).as_matrix()  # getJointInfo's axis: inertial frame
            axes.append(R @ np.asarray(p.getJointInfo(rid, j, physicsClientId=cid)[13], dtype=float))
            points.append(self._R_base_inv @ (np.asarray(state[4], dtype=float) - base))
        axes = np.array(axes)
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        K = np.zeros((7, 3, 3))
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axes[:, 2], axes[:, 1], -axes[:, 0]
        K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = axes[:, 2], -axes[:, 1], axes[:, 0]
        self._chain = (axes, np.array(points), K, K @ K, T0)
        for q in np.random.default_rng(1).uniform(-2.0, 2.0, (5, 7)):
            T = self.fk(q)
            P, R, _, _ = self.kinematics(q[None])
            off = float(np.linalg.norm(P[0] - T[:3, 3]))
            turn = float(np.degrees(Rotation.from_matrix(R[0] @ T[:3, :3].T).magnitude()))
            if off > 1e-3 or turn > 0.1:
                raise Refused(f"the arm's fast kinematics are {off * 1000:.1f} mm / {turn:.2f} deg off its model")

    def joint_offsets(self, Q):
        """(B, 7, 3): from each joint's origin to the tool, at Q (B, 7)."""
        return self.kinematics(Q, offsets=True)

    def kinematics(self, Q, offsets=False):
        """Q (B, 7) -> the tool's position (B, 3) and rotation (B, 3, 3) in arm_mount, and its linear and angular
        Jacobians (B, 3, 7)."""
        if self._chain is None:
            self._build_chain()
        axes, points, K, K2, T0 = self._chain
        Q = np.atleast_2d(np.asarray(Q, dtype=float))
        n = len(Q)
        sn, cs = np.sin(Q)[..., None, None], np.cos(Q)[..., None, None]
        E = np.eye(3) + sn * K + (1.0 - cs) * K2  # (B, 7, 3, 3): each joint's turn
        t = points - (E @ points[..., None])[..., 0]  # its translation: about the point on its axis
        R, d = np.broadcast_to(np.eye(3), (n, 3, 3)), np.zeros((n, 3))
        ang, at = np.empty((n, 3, 7)), np.empty((n, 3, 7))
        for i in range(7):
            ang[:, :, i] = R @ axes[i]
            at[:, :, i] = R @ points[i] + d
            d = d + (R @ t[:, i, :, None])[..., 0]
            R = R @ E[:, i]
        P = R @ T0[:3, 3] + d
        r = P[:, :, None] - at
        if offsets:
            return r.transpose(0, 2, 1)
        lin = np.empty_like(ang)
        lin[:, 0] = ang[:, 1] * r[:, 2] - ang[:, 2] * r[:, 1]
        lin[:, 1] = ang[:, 2] * r[:, 0] - ang[:, 0] * r[:, 2]
        lin[:, 2] = ang[:, 0] * r[:, 1] - ang[:, 1] * r[:, 0]
        return P, R @ T0[:3, :3], lin, ang

    def _solve_one(self, pos, R_inv, x, seed, lo, hi, rot_weight, stay, iterations):
        """_solve for one start, without its per-row bookkeeping."""
        axes, points, K, K2, T0 = self._chain
        tool0, R_tool = T0[:3, 3], T0[:3, :3] @ R_inv
        I3, w2, s2 = np.eye(3), rot_weight * rot_weight, stay * stay
        ang, at, J = np.empty((7, 3)), np.empty((7, 3)), np.empty((7, 6))

        def evaluate(x):
            sn, cs = np.sin(x)[:, None, None], np.cos(x)[:, None, None]
            E = I3 + sn * K + (1.0 - cs) * K2
            R, d = I3, np.zeros(3)
            for i in range(7):
                ang[i] = R @ axes[i]
                at[i] = Rp = R @ points[i] + d
                R = R @ E[i]
                d = Rp - R @ points[i]
            P = R @ tool0 + d
            r = P - at
            J[:, 0] = ang[:, 1] * r[:, 2] - ang[:, 2] * r[:, 1]
            J[:, 1] = ang[:, 2] * r[:, 0] - ang[:, 0] * r[:, 2]
            J[:, 2] = ang[:, 0] * r[:, 1] - ang[:, 1] * r[:, 0]
            J[:, 3:] = ang
            D = R @ R_tool  # turn error: its rotation vector
            v = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
            sine, cosine = 0.5 * float(np.sqrt(v @ v)), 0.5 * (D[0, 0] + D[1, 1] + D[2, 2] - 1.0)
            if sine > 1e-9:
                v = v * (0.5 * np.arctan2(sine, cosine) / sine)
            elif cosine < 0:  # half a turn off: any axis; the random starts cover it
                v = np.array([np.pi, 0.0, 0.0])
            else:
                v = 0.5 * v
            e = np.concatenate([P - pos, v])
            away = wrap(x - seed)
            We = e * W
            return We, J.copy(), away, float(e @ We) + s2 * float(away @ away)

        W = np.array([1.0, 1.0, 1.0, w2, w2, w2])
        We, Jx, away, cost = evaluate(x)
        mu = 1e-7
        for _ in range(iterations):
            g = Jx @ We + s2 * away
            H = (Jx * W) @ Jx.T
            H[np.diag_indices(7)] += s2 + mu
            held = ((x <= lo + 1e-12) & (g > 0)) | ((x >= hi - 1e-12) & (g < 0))
            if held.any():
                H[held, :] = 0.0
                H[:, held] = 0.0
                H[held, held] = 1.0
                g = np.where(held, 0.0, g)
            dx = -np.linalg.solve(H, g)
            biggest = float(np.abs(dx).max())
            if biggest > 0.5:
                dx *= 0.5 / biggest
            trial = np.minimum(np.maximum(x + dx, lo), hi)
            step = float(np.abs(trial - x).max())
            new = evaluate(trial)
            if new[3] < cost:
                small = step < 1e-6 or cost - new[3] < 1e-13
                x, (We, Jx, away, cost) = trial, new
                mu = max(mu * 0.2, 1e-9)
                if small:
                    break
            else:
                if step < 1e-7 or mu > 1e3:
                    break
                mu *= 10.0
        return x

    def _solve(self, pos, R_inv, X, seed, lo, hi, rot_weight, stay, iterations):
        """Levenberg-Marquardt on each row of X (B, 7) at once, inside [lo, hi] (a joint pushed against its bound is
        held there): the joints minimizing |position error|^2 + |rot_weight x rotation error|^2 +
        |stay x (x - seed)|^2."""

        def evaluate(X):
            P, R, lin, ang = self.kinematics(X)
            rot = Rotation.from_matrix(R @ R_inv).as_rotvec()
            e = np.concatenate([P - pos, rot_weight * rot], axis=1)
            away = stay * wrap(X - seed)
            return e, np.concatenate([lin, rot_weight * ang], axis=1), away, np.sum(e * e, 1) + np.sum(away * away, 1)

        n = len(X)
        mu = np.full(n, 1e-4)
        e, J, away, cost = evaluate(X)
        live = np.ones(n, dtype=bool)
        eye = np.eye(7)
        for _ in range(iterations):
            Jt = J.transpose(0, 2, 1)
            g = (Jt @ e[..., None])[..., 0] + stay * away
            held = ((X <= lo + 1e-12) & (g > 0)) | ((X >= hi - 1e-12) & (g < 0))
            H = Jt @ J + (stay * stay + mu)[:, None, None] * eye
            free = (~held).astype(float)
            H = H * free[:, :, None] * free[:, None, :] + held[:, :, None] * eye
            dx = -np.linalg.solve(H, (g * free)[..., None])[..., 0]
            dx *= np.minimum(1.0, 0.5 / np.maximum(np.max(np.abs(dx), axis=1), 1e-12))[:, None]
            trial = np.clip(X + dx, lo, hi)
            step = np.max(np.abs(trial - X), axis=1)
            e2, J2, away2, cost2 = evaluate(trial)
            better = cost2 < cost
            gain = cost - cost2
            X = np.where(better[:, None], trial, X)
            e, J, away = (
                np.where(better[:, None], e2, e),
                np.where(better[:, None, None], J2, J),
                np.where(better[:, None], away2, away),
            )
            live &= ~((better & ((step < 1e-6) | (gain < 1e-13))) | (~better & ((step < 1e-9) | (mu > 1e3))))
            cost = np.where(better, cost2, cost)
            mu = np.where(better, np.maximum(mu * 0.2, 1e-9), mu * 5.0)
            if not live.any():
                break
        return X

    def ik(self, pos, quat, seed, restarts=40, rot_weight=0.2, stay=0.0):
        """Joints putting the tool frame at (pos, quat), or None. stay > 0 pulls the answer toward
        the seed (m per rad): 7 joints for a 6-number pose, so without it consecutive small steps
        slide along the spare freedom. Of the solutions within IK_TOL / IK_ROT_TOL_DEG and the
        joint limits, the one that moves the joints least from the seed; continuous joints in
        [-pi, pi). The seed's own solution, when it moves no joint 30 deg, is taken; else `restarts` random starts
        are solved too, all at once. Every answer is checked on the sim's FK."""
        seed = np.asarray(seed, dtype=float)
        target = Rotation.from_quat(quat)
        pos, R_inv = np.asarray(pos, dtype=float), target.inv().as_matrix()
        lo = np.array([a + LIMIT_MARGIN if a < b else -np.inf for a, b in self.limits])
        hi = np.array([b - LIMIT_MARGIN if a < b else np.inf for a, b in self.limits])

        def pick(X, best=None):
            X = np.array(X)
            X[:, CONTINUOUS] = wrap(X[:, CONTINUOUS])
            for q in X:
                move = float(np.max(np.abs(wrap_deg(q - seed))))
                if best is not None and move >= best[0]:
                    continue
                T = self.fk(q)
                err = np.linalg.norm(T[:3, 3] - pos)
                rot = np.degrees((Rotation.from_matrix(T[:3, :3]) * target.inv()).magnitude())
                if err <= IK_TOL and rot <= IK_ROT_TOL_DEG and not self.limit_violations(q):
                    best = (move, q)
            return best

        def solved(starts, iterations):
            return self._solve(pos, R_inv, np.atleast_2d(starts), seed, lo, hi, rot_weight, stay, iterations)

        self.checkpoint()
        if self._chain is None:
            self._build_chain()
        first = np.clip(seed, lo + 1e-6, hi - 1e-6)
        best = pick([self._solve_one(pos, R_inv, first, seed, lo, hi, rot_weight, stay, 60)])
        if restarts and (best is None or best[0] >= 30.0):
            rng = np.random.default_rng(0)
            starts = rng.uniform(np.maximum(lo, -np.pi), np.minimum(hi, np.pi), (int(restarts), 7))
            best = pick(solved(starts, 60), best)
        return None if best is None else best[1]


def plan_descent(model, q_start, floor_z, step=PATH_STEP, log=None):
    """Joint targets every `step` straight down from q_start's tool pose to floor_z, orientation
    kept. Returns (tool z values, joint arrays); the first entry is q_start itself. Ends early (with
    a note to `log`) where the arm can't go further straight down, if it got at least 1 cm."""
    T = model.fk(q_start)
    quat = Rotation.from_matrix(T[:3, :3]).as_quat()
    zs = np.arange(T[2, 3], floor_z - 1e-9, -step)
    qs, seed = [np.asarray(q_start, dtype=float)], np.asarray(q_start, dtype=float)
    for z in zs[1:]:
        q = model.ik([T[0, 3], T[1, 3], z], quat, seed, restarts=0, stay=0.01)
        if q is None or np.max(np.abs(wrap_deg(q - seed))) > 3.0 * step / PATH_STEP:
            got = T[2, 3] - zs[len(qs) - 1]
            if got >= 0.01:
                if log is not None:
                    log(f"note: the arm can only go {got * 100:.0f} cm straight down from here (reach / joint limits)")
                zs = zs[: len(qs)]
                break
            raise Refused(f"lower: can't go straight down from z={T[2, 3]:.3f}")
        qs.append(q)
        seed = q
    return np.asarray(zs), np.array(qs)


LINE_TOL = 0.01  # m: every pose of the reach-in within this of its line ...
LINE_TOL_DEG = 2.0  # ... and pointing within this of the oven's axis


def check_line(model, qs, a, b, axis, name):
    """Refused unless the tool at every joints of qs lies within LINE_TOL of the segment a-b and (axis not None)
    points (horizontally) within LINE_TOL_DEG of `axis`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = None if axis is None else np.asarray(axis, float)
    ab = b - a
    for i, q in enumerate(qs):
        T = model.fk(q)
        p = T[:3, 3]
        t = 0.0 if ab @ ab < 1e-12 else float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0))
        off = float(np.linalg.norm(p - (a + t * ab)))
        h = np.array([T[0, 2], T[1, 2]])
        turn = (
            0.0
            if axis is None
            else float(np.degrees(np.arccos(np.clip(h @ axis[:2] / max(np.linalg.norm(h), 1e-9), -1.0, 1.0))))
        )
        if off > LINE_TOL or turn > LINE_TOL_DEG:
            raise Refused(
                f"{name}: pose {i} has the tool at {np.round(p, 3).tolist()}, {off * 100:.1f} cm off its line "
                f"{np.round(a, 3).tolist()} -> {np.round(b, 3).tolist()} and {turn:.1f} deg off the oven's axis"
            )


def plan_line(model, q_start, delta, name="line", step=RETREAT_STEP, pitch_deg=0.0):
    """Shared straight IK, solved in the requested direction from this start."""
    return shared_planner.line(sys.modules[__name__], model, q_start, delta, name, step, pitch_deg)


def minjerk_distance(u):
    u = min(max(u, 0.0), 1.0)
    return 10 * u**3 - 15 * u**4 + 6 * u**5


def minjerk_time(d):
    """The time fraction at which a minimum-jerk move is fraction d of the way along."""
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if minjerk_distance(mid) < d else (lo, mid)
    return (lo + hi) / 2


# ---------------------------------------------------------------------------------------------
# Joint impedance (take_out's last stretch in), and the gripper.
# ---------------------------------------------------------------------------------------------
LOOSE_TOL_RAD = 0.5  # path/goal tolerance of the impedance moves: the compliant arm lags
HOLD_S = 0.5  # s, the settle's and hold's single point
Z_STILL_SPEED = 0.002  # m/s, |vz| under this = still
SETTLE_STILL_S = 0.1  # after the settle the hand must be still this long ...
SETTLE_WAIT_S = 5.0  # ... within this long
EXIT_SETTLE_S = 1.0  # leaving impedance: wait at most this long for the arm to be still ...
EXIT_HOLD_S = 0.3  # ... then a position goal on the current joints, this long
STILL_AFTER_S = 1.0  # after an impedance move: wait at most this long for the arm to be still
OPEN_WAIT_S = 3.0  # ... within this long of the open command (sent twice at most)
GRIPPER_FULL_RAD = 0.8  # the finger knuckle's travel (the URDF's limit) = gripper position 1.0 (closed)
# In the oven the gripper opens only to RELEASE_OPEN (gripper position, 0 = fully open): the fingers stand
# vertically, and fully open they span ~15.5 cm of the ~17.5 cm between the glass and the ceiling (1.0 cm each
# side at best); at 0.5 they leave ~2 cm free on each side of the container's wall.
PULL_OUT_RISE = 0.01  # m: the open lower finger all but touches the glass, so the hand comes up this much ...
PULL_OUT_RISE_OVER = 0.12  # ... over the first this far (m) back, not on the spot under the container's brim
RELEASE_OPEN = 0.5
RELEASE_TOL = 0.05  # the gripper must reach RELEASE_OPEN within this


def points(times, qs):
    """[(t, positions, velocities)] for execute_joint_trajectory; no velocities (the driver
    interpolates), as the RAMMP-table goals ran."""
    return [(float(t), [float(v) for v in q], []) for t, q in zip(times, qs, strict=True)]


ROT_LENGTH = 0.25  # m per rad: how a turn of the hand, or of any joint, counts in a path's length -- at a peak
# path speed v, nothing turns faster than v / ROT_LENGTH (16 cm/s -> ~37 deg/s)


def pose_lengths(model, qs):
    """Per segment of joint waypoints qs, the length a move is timed by (m): the tool's travel, or the hand's
    turn x ROT_LENGTH, or the largest joint change x ROT_LENGTH, whichever is longest. Timed by the tool's
    travel alone, a stretch where the hand mostly turns (the transit re-aiming it at the oven) gets almost no time
    and the wrist whips round (119 deg/s, a joint at 150 deg/s, 2026-11-04)."""
    T = [model.fk(np.asarray(q, dtype=float)) for q in qs]
    out = []
    for (a, b), (qa, qb) in zip(zip(T[:-1], T[1:], strict=True), zip(qs[:-1], qs[1:], strict=True), strict=True):
        turn = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
        joint = float(np.max(np.abs(wrap(np.asarray(qb, dtype=float) - np.asarray(qa, dtype=float)))))
        out.append(max(float(np.linalg.norm(b[:3, 3] - a[:3, 3])), ROT_LENGTH * float(turn), ROT_LENGTH * joint))
    return out


def compliant(gains):
    """The impedance gains for execute_joint_trajectory: kq, zeta, torque_limit only. The driver refuses any other
    key (gen_1_5 2026-12-09: "path_tol" was refused); the loose path tolerance
    goes in execute_joint_trajectory's own path_tolerance."""
    return {k: gains[k] for k in ("kq", "zeta", "torque_limit")}


def hold_goal(arm, q, gains, hold_s=HOLD_S):
    """An IMPEDANCE goal holding joints q (LATEST_WINS: it replaces whatever holds the arm)."""
    return arm.execute_joint_trajectory(
        JOINTS,
        points([hold_s], [q]),
        path_tolerance=LOOSE_TOL_RAD,
        goal_tolerance=LOOSE_TOL_RAD,
        control_mode=IMPEDANCE,
        preemption=LATEST_WINS,
        gains=gains,
    )


def wait_still(arm, timeout_s, hold_s=0.2, checkpoint=lambda: None):
    """Wait until the flange's z velocity has been ~0 for hold_s (at most timeout_s)."""
    t0, since = time.monotonic(), None
    while time.monotonic() - t0 < timeout_s:
        checkpoint()
        ee = arm.ee_state()
        still = abs(float(ee.linear[2])) < Z_STILL_SPEED
        since = (since or time.monotonic()) if still else None
        if since is not None and time.monotonic() - since >= hold_s:
            return True
        time.sleep(0.02)
    return False


def exit_impedance(arm, log):
    """Back to POSITION control without a jump: in impedance the arm sits a few cm off its
    setpoint, so switching on that setpoint would pull it there. Wait until still, then a POSITION
    goal whose setpoint IS the current joints."""
    wait_still(arm, EXIT_SETTLE_S)
    q = arm.raw_joints()
    res = arm.execute_joint_trajectory(
        JOINTS, points([EXIT_HOLD_S], [q]), control_mode=POSITION, preemption=LATEST_WINS
    )
    log(
        "impedance off: position setpoint = the current joints"
        + ("" if res.error_code == SUCCESSFUL else f" ({res.error_string})")
    )


def open_to(arm, log, position=RELEASE_OPEN, checkpoint=lambda: None):
    """Open the gripper to `position` (0 = fully open); Refused (hand NOT backed out) unless it gets within
    RELEASE_TOL of it (the command is sent twice at most, OPEN_WAIT_S each)."""
    pos = float(arm.gripper_state().position)
    for attempt in (1, 2):
        arm.gripper(position)
        t0 = time.monotonic()
        while time.monotonic() - t0 < OPEN_WAIT_S:
            pos = float(arm.gripper_state().position)
            if pos <= position + RELEASE_TOL:
                break
            checkpoint()
            time.sleep(0.05)
        if pos <= position + RELEASE_TOL:
            break
        log(
            f"gripper at {pos:.2f}, not {position:.2f}, after {OPEN_WAIT_S:.0f} s"
            + (" -- sending it again" if attempt == 1 else "")
        )
    log(f"gripper opened to {pos:.2f} (asked {position:.2f}; 0 = fully open)")
    if pos > position + RELEASE_TOL:
        raise Refused(f"STOPPED, hand NOT backed out: the gripper only opened to {pos:.2f} (asked {position:.2f})")


# ---------------------------------------------------------------------------------------------
# Into the microwave.
#
# For the aim, the held tupperware is a BOX_SIDE x BOX_SIDE x (BOX_BELOW + BOX_ABOVE) box centred on the hand's axis as
# container_in_hand has it. The target puts that centre over the placement point, the tool `above` over the turntable
# glass, the hand pointing along the oven's axis turned by a heading offset. The pre-insert pose is back along that
# heading until the whole box is at least INSERT_OUT outside the outer front. The checks have the container at true size
# (Held).
# ---------------------------------------------------------------------------------------------
BOX_SIDE, BOX_BELOW, BOX_ABOVE = (
    0.18,
    0.05,
    0.05,
)  # m: the tupperware's box (17 cm across, 1 cm margin); BOX_BELOW = tool frame to its bottom
INSERT_OUT = 0.03  # m, the pre-insert pose: the whole box this far outside the outer front
LINE_STEP = 0.004  # m, between the straight line's joint waypoints
TRANSIT_STEP_DEG = 1.0  # the tilt check interpolates the transit to at most this per joint ...
LINE_STEP_DEG = 0.5  # ... and the straight lines (in, down, out) to this
END_TOL, END_TOL_DEG = 0.01, 2.0  # m, deg: the line in ends this close to the target, pointing along the heading
RELEASE_CHECK_M = 0.01  # m: the release and the way out are planned and checked before anything moves with the
# container's base this far over the glass as the fit has it; again from where the hand really is after the lowering


class StageFailed(Refused):
    """A heading's plan failed at `stage` for `reason`."""

    def __init__(self, stage, reason):
        super().__init__(f"{stage}: {reason}")
        self.stage, self.reason = stage, reason


class PlanDeadline(Exception):
    """The planning time is used up. Not a Refused: no candidate's failure, it ends the whole search."""


@contextmanager
def planning_deadline(cfg, deadline):
    """For the block, cfg["checkpoint"] (called all through planning) also ends it by PlanDeadline once
    time.monotonic() is past `deadline`."""
    had, before = "checkpoint" in cfg, cfg.get("checkpoint", lambda: None)

    def checkpoint():
        before()
        if time.monotonic() > deadline:
            raise PlanDeadline

    cfg["checkpoint"] = checkpoint
    try:
        yield
    finally:
        if had:
            cfg["checkpoint"] = before
        else:
            del cfg["checkpoint"]


def _stage(stage, fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except StageFailed:
        raise
    except Refused as e:
        raise StageFailed(stage, str(e)) from e


class Oven:
    """The located opening (microwave_detection.fit_interior's result): b0 the middle of its bottom edge on the frame
    plane, n into the oven, w its left. Oven coordinates: A along w, S along n, Z up from b0."""

    def __init__(self, fit):
        self.n = np.asarray(fit["insertion_axis"], dtype=float)
        self.w = np.asarray(fit["lateral_axis_left"], dtype=float)
        corners = np.asarray(fit["opening_corners"], dtype=float)  # BR, BL, TL, TR
        self.b0 = 0.5 * (corners[0] + corners[1])
        self.point = np.asarray(fit["point"], dtype=float)
        self.floor_z = float(fit["floor_z"])
        self.yaw_deg = float(np.degrees(np.arctan2(self.n[1], self.n[0])))

    def to_oven(self, P):
        q = np.asarray(P, dtype=float) - self.b0
        return np.c_[q @ self.w, q @ self.n, q[:, 2]]

    def box(self, name, ra, rs, rz):
        """An obstacle box from its A, S, Z ranges: dict(name, position, rpy_deg, dims) in the world."""
        (a0, a1), (s0, s1), (z0, z1) = ra, rs, rz
        c = self.b0 + (a0 + a1) / 2 * self.w + (s0 + s1) / 2 * self.n + np.array([0.0, 0.0, (z0 + z1) / 2])
        return dict(
            name=name,
            position=[float(v) for v in c],
            rpy_deg=[0.0, 0.0, self.yaw_deg],
            dims=[float(s1 - s0), float(a1 - a0), float(z1 - z0)],
        )


def _world_pose(model, pos, quat=(0.0, 0.0, 0.0, 1.0)):
    """arm_mount -> the sim's world frame."""
    import pybullet as p

    base = model.scene.robot_base_pose
    return p.multiplyTransforms(
        list(base.position),
        list(base.orientation),
        [float(v) for v in pos],
        [float(v) for v in quat],
        physicsClientId=model.rb.physics_client_id,
    )


def _box_body(model, box):
    import pybullet as p

    cid = model.rb.physics_client_id
    shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[d / 2 for d in box["dims"]], physicsClientId=cid)
    pos, orn = _world_pose(model, box["position"], Rotation.from_euler("xyz", box["rpy_deg"], degrees=True).as_quat())
    return p.createMultiBody(0, shape, basePosition=pos, baseOrientation=orn, physicsClientId=cid)


def finger_clearance(rb, q, bodies, closed):
    """sim.clearance with `closed` True/False, or with the fingers at the angle `closed` (rad, 0 = open)."""
    if isinstance(closed, bool):
        return sim.clearance(rb, q, bodies, closed=closed)
    import pybullet as p

    cid = rb.physics_client_id
    for j, jj in enumerate(sim.ARM):
        p.resetJointState(rb.robot_id, jj, float(q[j]), physicsClientId=cid)
    for jj in sim.FINGER_JOINTS:
        p.resetJointState(rb.robot_id, jj, sim.FINGER_CLOSE_SIGN[jj] * float(closed), physicsClientId=cid)
    best = (9.0, "")
    for bid, name in bodies:
        for pt in p.getClosestPoints(rb.robot_id, bid, sim.CLEARANCE_QUERY_M, physicsClientId=cid):
            if pt[8] < best[0]:
                ln = p.getJointInfo(rb.robot_id, pt[3], physicsClientId=cid)[12].decode() if pt[3] >= 0 else "base"
                best = (float(pt[8]), f"{ln} vs {name}")
    return best


def finger_distances(rb, q, bodies, closed):
    """finger_clearance to each of `bodies`: [(distance, "link vs box")], (9.0, "") for one out of reach."""
    import pybullet as p

    cid = rb.physics_client_id
    angle = (sim.FINGER_CLOSED_RAD if closed else sim.FINGERTIP_OPEN_RAD) if isinstance(closed, bool) else float(closed)
    for j, jj in enumerate(sim.ARM):
        p.resetJointState(rb.robot_id, jj, float(q[j]), physicsClientId=cid)
    for jj in sim.FINGER_JOINTS:
        p.resetJointState(rb.robot_id, jj, sim.FINGER_CLOSE_SIGN[jj] * angle, physicsClientId=cid)
    out = []
    for bid, name in bodies:
        near = min(
            p.getClosestPoints(rb.robot_id, bid, sim.CLEARANCE_QUERY_M, physicsClientId=cid),
            key=lambda pt: pt[8],
            default=None,
        )
        if near is None:
            out.append((9.0, ""))
        else:
            link = p.getJointInfo(rb.robot_id, near[3], physicsClientId=cid)[12].decode() if near[3] >= 0 else "base"
            out.append((float(near[8]), f"{link} vs {name}"))
    return out


class Held(SharedHeld):
    """The shared true-size held container, on this module's arm model."""

    def __init__(self, model, q_grasp=None):
        super().__init__(model, q_grasp, motion=sys.modules[__name__])

    def distances(self, T, bodies):
        """clearance to each of `bodies`: [(distance, "container vs box")], (9.0, "") for one out of reach."""
        import pybullet as p
        from microwave_common.payload import CONTAINER_REACH, SAG_PIVOT

        cid = self.model.rb.physics_client_id
        z = T[:3, 2]
        level = np.array([z[0], z[1], 0.0]) / np.linalg.norm(z[:2])
        pivot = T[:3, 3] + SAG_PIVOT * level
        pitched = 0.0 if self.grasp_pitch is None else nose_down_deg(T) - self.grasp_pitch
        out, turned = [(9.0, "")] * len(bodies), {}
        for body, mid, sag in self.bodies:
            if sag not in turned:
                R = Rotation.from_rotvec(np.radians(sag + pitched) * np.cross(UP, level))
                turned[sag] = (R.apply(level), R.apply(UP), R.as_quat())
            along, up, quat = turned[sag]
            pos, orn = _world_pose(self.model, pivot + (CONTAINER_REACH - SAG_PIVOT) * along + mid * up, quat)
            p.resetBasePositionAndOrientation(body, pos, orn, physicsClientId=cid)
            for k, (bid, name) in enumerate(bodies):
                for pt in p.getClosestPoints(body, bid, sim.CLEARANCE_QUERY_M, physicsClientId=cid):
                    if pt[8] < out[k][0]:
                        out[k] = (float(pt[8]), f"the {'sagging ' if sag else ''}container vs {name}")
        return out


def check_route(model, checker, held, legs, clear_min, checkpoint=lambda: None):
    return shared_planner.check_route(sys.modules[__name__], model, checker, held, legs, clear_min, checkpoint)


def check_actual(cfg, phase, qs, carrying, fingers=True, on_floor=False):
    """Gate every regenerated execution path using the same true-size scene as planning."""
    if "check_actual" in cfg:
        cfg["check_actual"](phase, qs, carrying, fingers, on_floor)


def cavity_line(model, q, target, cfg, phase, carrying, direction, fingers=True, on_floor=False):
    return shared_planner.cavity_leg(
        sys.modules[__name__],
        model,
        q,
        target,
        direction=direction,
        carrying=carrying,
        pitch_deg=nose_down_deg(model.fk(q)),
        label=phase,
        check=lambda label, qs, loaded: check_actual(cfg, label, qs, loaded, fingers, on_floor),
    )


class Checker:
    """The obstacle boxes as bodies in the shared sim, for clearance checks (the arm and gripper; the held
    container: Held). close() removes them; use it in a finally."""

    def __init__(self, model, boxes):
        self.model, self.bodies = model, []
        try:
            for b in boxes:
                self.bodies.append((_box_body(model, b), b["name"]))
        except BaseException:
            self.close()
            raise

    def clearance(self, q, closed=True):
        """(smallest distance, "link vs box") at joints q from every arm and gripper link (`closed`: True closed,
        False fully open, a number: the fingers at that angle in rad) to every box."""
        return finger_clearance(self.model.rb, q, self.bodies, closed)

    def lower(self, prefix, by):
        """The bodies named `prefix`... `by` m lower."""
        import pybullet as p

        cid = self.model.rb.physics_client_id
        down = Rotation.from_quat(self.model.scene.robot_base_pose.orientation).apply([0.0, 0.0, -float(by)])
        for bid, name in self.bodies:
            if name.startswith(prefix):
                at, orn = p.getBasePositionAndOrientation(bid, physicsClientId=cid)
                p.resetBasePositionAndOrientation(bid, np.asarray(at) + down, orn, physicsClientId=cid)

    def close(self):
        import pybullet as p

        cid = self.model.rb.physics_client_id
        for bid, _ in self.bodies:
            p.removeBody(bid, physicsClientId=cid)
        self.bodies = []


def heading_pose(model, q0, oven, offset_deg, above, closer=0.0, insert_out=INSERT_OUT):
    """The place for a heading `offset_deg` off the oven's axis (+ = to the left, about up): heading,
    quat (the hand's orientation at q0 turned about up to face along the heading, so its tilt is kept),
    target (the tool with the box's centre over the placement point, `above` over the glass), pre (the
    pre-insert pose, insert_m back along the heading: the whole box `insert_out` outside the outer front)."""
    T0 = model.fk(q0)
    h0 = np.array([T0[0, 2], T0[1, 2], 0.0])
    h0 /= np.linalg.norm(h0)
    off = np.radians(offset_deg)
    h = Rotation.from_rotvec([0.0, 0.0, off]).apply(np.r_[oven.n[:2], 0.0])
    turn = np.arctan2(np.cross(h0, h)[2], h0 @ h)
    quat = Rotation.from_matrix(Rotation.from_rotvec([0.0, 0.0, turn]).as_matrix() @ T0[:3, :3]).as_quat()
    point = oven.point - closer * oven.n  # the spot, `closer` (m) back toward the opening
    target = np.r_[point[:2] - container_reach(Rotation.from_quat(quat).as_matrix()) * h[:2], oven.floor_z + above]
    # from the box's far side insert_out outside the outer front to the target, along the heading
    insert_m = ((point - oven.b0) @ oven.n + BOX_SIDE / 2 + microwave_detection.RECESS + insert_out) / max(
        np.cos(off), 0.3
    )
    return dict(
        offset_deg=float(offset_deg), heading=h, quat=quat, target=target, pre=target - insert_m * h, insert_m=insert_m
    )


def joint_delta(a, b):
    """b - a per joint (rad): the continuous joints (rammp_arm.CONTINUOUS) the short way round, the limited ones
    as they are (they can't wrap)."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    d[CONTINUOUS] = wrap(d[CONTINUOUS])
    return d


def joint_travel_deg(qs):
    """Each joint's total travel (deg) along the waypoints qs."""
    qs = [np.asarray(q, dtype=float) for q in qs]
    return np.degrees(sum((np.abs(joint_delta(a, b)) for a, b in zip(qs[:-1], qs[1:], strict=True)), np.zeros(7)))


def dense(qs, step_deg):
    """qs with joint-space points added so no joint moves more than step_deg between two: each step the
    short way round (wrapped), as the driver's interpolation goes."""
    qs = [np.asarray(q, dtype=float) for q in qs]
    out = [qs[0]]
    for a, b in zip(qs[:-1], qs[1:], strict=True):
        d = joint_delta(a, b)
        k = max(1, int(np.ceil(np.max(np.abs(d)) / np.radians(step_deg))))
        out += [a + d * (i / k) for i in range(1, k + 1)]
    return out


BEYOND_TOOL = 0.30  # m: every point of the gripper and the held box is within this of the tool frame


def joint_radii_each(model, Q):
    """joint_radii at every row of Q (n, 7) at once."""
    return np.linalg.norm(model.joint_offsets(Q), axis=2) + BEYOND_TOOL


def check_tilt(model, legs, R0, tilt_max, stage="check"):
    """The hand's tilt vs the tool orientation R0 at every densely interpolated pose of the legs (name, joint
    waypoints, step_deg): the largest; StageFailed(stage, ...) above tilt_max. No collision check."""
    up_tool = np.asarray(R0).T @ UP
    tilt = 0.0
    for _, qs, step_deg in legs:
        R = model.kinematics(dense(qs, step_deg))[1]
        tilt = max(tilt, float(np.degrees(np.max(np.arccos(np.clip((R @ up_tool) @ UP, -1.0, 1.0))))))
    if tilt > tilt_max:
        raise StageFailed(stage, f"tilt {tilt:.1f} deg > {tilt_max:.1f}")
    return tilt


def end_pose_error(model, q, target, heading):
    """(m, deg): the tool at q from `target`, its horizontal pointing from `heading`."""
    T = model.fk(q)
    off = float(np.linalg.norm(T[:3, 3] - np.asarray(target, dtype=float)))
    h = np.array([T[0, 2], T[1, 2]])
    turn = float(np.degrees(np.arccos(np.clip(h @ np.asarray(heading)[:2] / max(np.linalg.norm(h), 1e-9), -1.0, 1.0))))
    return off, turn


TRANSIT_STEP = 0.01  # m, between the straight transit's joint waypoints
TRANSIT_TURN_DEG = 2.0  # ... and at most this much turn between two
TRANSIT_JUMP_DEG = 8.0  # ... and no joint more than this


def straight_transit(model, q0, pos, quat):
    """The hand straight from where it is at q0 to (pos, quat), turning evenly on the way: the plan (t, q, qd), timed
    as the straight lines are. The place only moves right and in, so no detour is planned: what is in the way refuses
    the candidate (plan_place_in's checks). Raises StageFailed("transit", ...)."""
    q0 = np.asarray(q0, dtype=float)
    T = model.fk(q0)
    R0 = Rotation.from_matrix(T[:3, :3])
    turn = (Rotation.from_quat(quat) * R0.inv()).as_rotvec()
    move = np.asarray(pos, dtype=float) - T[:3, 3]
    far = max(np.linalg.norm(move) / TRANSIT_STEP, np.degrees(np.linalg.norm(turn)) / TRANSIT_TURN_DEG)
    n = max(2, int(np.ceil(far)))
    qs = [q0]
    for k in range(1, n + 1):
        to = (Rotation.from_rotvec(k / n * turn) * R0).as_quat()
        q = model.ik(T[:3, 3] + k / n * move, to, qs[-1], restarts=0, stay=0.01)
        if q is None or np.max(np.abs(wrap_deg(q - qs[-1]))) > TRANSIT_JUMP_DEG:
            raise StageFailed("transit", f"the arm can't go straight to the opening ({k * 100 // n}% of the way)")
        qs.append(q)
    return _stage("transit", shared_planner.straight_plan, sys.modules[__name__], model, qs)


SELF_MIN = 0.01  # m, the arm's own parts at least this far from each other on the place's straight moves


def check_self(model, legs, checkpoint=lambda: None):
    """The arm against itself, which cuRobo used to watch: every two parts at least three joints apart (the gripper
    counts as the last). `legs`: (name, joint waypoints). StageFailed("self", ...)."""
    import pybullet as p

    cid, rid = model.rb.physics_client_id, model.rb.robot_id
    names = {
        j: p.getJointInfo(rid, j, physicsClientId=cid)[12].decode()
        for j in range(p.getNumJoints(rid, physicsClientId=cid))
    }
    order = {j: k for k, j in enumerate(sim.ARM)}
    place = {-1: -1}  # link -> how many arm joints come before it
    for j in names:
        up = j
        while up not in order and up != -1:
            up = p.getJointInfo(rid, up, physicsClientId=cid)[16]
        place[j] = order.get(up, -1)
    names[-1] = "base"
    for leg, qs in legs:
        for q in dense(qs, 3.0):
            checkpoint()
            finger_clearance(model.rb, q, [], True)  # sets the joints
            p.performCollisionDetection(physicsClientId=cid)
            for pt in p.getClosestPoints(rid, rid, SELF_MIN, physicsClientId=cid):
                a, b = pt[3], pt[4]
                if abs(place[a] - place[b]) >= 3 and pt[8] < SELF_MIN:
                    raise StageFailed("self", f"{leg}: {names[a]} comes within {pt[8] * 100:.1f} cm of {names[b]}")


# --- one motion through several legs ---
JOIN = (0.45, 0.25, 0.0)  # how much of the shorter of two legs' time they share: the most that passes every check
JOIN_MAX_S = 0.8  # ... but never more than this of it
JOIN_HZ = 50.0  # the joined motion's samples per second
JOINT_MAX_RADPS = 1.1  # no joint faster than this anywhere in it (the driver's limits: 1.4, the wrist 1.22)
TURN_RADPS = 0.4  # the hand's average turning speed in a leg
LEG_MIN_S = 0.8


def timed_leg(model, qs, speed):
    """(duration s, joints at a time) of one leg: its joints on the min-jerk clock, `speed` m/s on average."""
    from scipy.interpolate import CubicHermiteSpline

    from . import stream

    qs = np.asarray(_unwrap_from(qs[0], qs), dtype=float)
    a, b = model.fk(qs[0]), model.fk(qs[-1])
    far = sum(np.linalg.norm(model.fk(y)[:3, 3] - model.fk(x)[:3, 3]) for x, y in zip(qs[:-1], qs[1:], strict=True))
    turn = (Rotation.from_matrix(b[:3, :3]) * Rotation.from_matrix(a[:3, :3]).inv()).magnitude()
    T = max(far / speed, turn / TURN_RADPS, LEG_MIN_S)
    m = minjerk_timed(model, qs, stream.min_jerk)
    path = CubicHermiteSpline(m.t - m.t[0], m.q, m.qd)
    span = float(m.t[-1] - m.t[0])
    return T, lambda t: path(min(max(t / T, 0.0), 1.0) * span)


def steady_leg(model, qs, speed, ramp_s=0.4):
    """timed_leg at a steady `speed` (m/s), easing in and out over ramp_s: no faster anywhere, unlike min-jerk's
    middle. For the lowering, which meets the glass somewhere on the way."""
    from scipy.interpolate import CubicSpline

    qs = np.asarray(_unwrap_from(qs[0], qs), dtype=float)
    p = np.array([model.fk(q)[:3, 3] for q in qs])
    at = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    keep = np.r_[True, np.diff(at) > 1e-6]
    path, far = CubicSpline(at[keep], qs[keep], axis=0), float(at[-1])
    ramp = min(ramp_s, far / speed)
    T = far / speed + ramp

    def along(t):
        t = min(max(t, 0.0), T)

        # each ramp's speed is a half cosine: half as far as the steady speed would go
        def eased(x):
            return speed * (x / 2 - ramp / (2 * np.pi) * np.sin(np.pi * x / ramp))

        if t < ramp:
            return eased(t)
        if t > T - ramp:
            return far - eased(T - t)
        return speed * ramp / 2 + speed * (t - ramp)

    return T, lambda t: path(min(max(along(t), 0.0), far))


def joined(legs, share):
    """(t, q, qd, each leg's start) of one motion through `legs` (duration, joints at a time), each starting where the
    one before ends: a leg begins while the one before it slows down (`share` of the shorter's time), their moves
    added up, so the hand rounds the corner instead of stopping on it. Slowed as a whole to JOINT_MAX_RADPS."""
    starts = [0.0]
    for (Ta, _), (Tb, _) in zip(legs[:-1], legs[1:], strict=True):
        starts.append(starts[-1] + Ta - min(share * min(Ta, Tb), JOIN_MAX_S))
    T = max(at + leg[0] for at, leg in zip(starts, legs, strict=True))
    t = np.linspace(0.0, T, max(3, int(np.ceil(T * JOIN_HZ)) + 1))
    first = np.asarray(legs[0][1](0.0), dtype=float)
    q = np.array([first + sum(leg(x - at) - leg(0.0) for at, (_, leg) in zip(starts, legs, strict=True)) for x in t])
    qd = np.gradient(q, t, axis=0)
    slow = max(1.0, float(np.abs(qd).max()) / JOINT_MAX_RADPS)
    t, qd = t * slow, qd / slow
    qd[0] = qd[-1] = 0.0
    return t, q, qd, [at * slow for at in starts]


def join_approach(model, checker, held, Qs, line, down, cfg, R0):
    """The approach as one motion: over to the opening, in, and down (`down`: past where the container meets the
    glass, which stops it), joined as much as passes every check: dict(t, q, qd, down_from s). StageFailed if none."""
    legs = [timed_leg(model, Qs, cfg["stream_speed"]), timed_leg(model, line, cfg["stream_speed"])]
    legs.append(steady_leg(model, down, cfg["lowering_speed"]))
    why = None
    for share in JOIN:
        t, q, qd, starts = joined(legs, share)
        k = int(np.searchsorted(t, starts[2]))
        try:
            check_tilt(model, [("approach", q, LINE_STEP_DEG)], R0, cfg["tilt_max_deg"])
            check_route(
                model,
                checker,
                held,
                [("approach", q[: k + 1], True, True, False), ("lowering", q[k:], True, True, True)],
                cfg["clear_min"],
                cfg.get("checkpoint", lambda: None),
            )
            return dict(
                t=t, q=q, qd=qd, in_by=starts[1] + legs[1][0] * t[-1] / max(1e-9, sum_time(legs, share)), share=share
            )
        except StageFailed as error:
            why = error
    raise why


def sum_time(legs, share):
    """joined's duration before it is slowed to JOINT_MAX_RADPS."""
    at = 0.0
    end = legs[0][0]
    for (Ta, _), (Tb, _) in zip(legs[:-1], legs[1:], strict=True):
        at += Ta - min(share * min(Ta, Tb), JOIN_MAX_S)
        end = max(end, at + Tb)
    return end


def plan_place_in(model, checker, cand, Qs, floor_z, cfg, held):
    """Check a complete candidate before anything moves, every leg against the same true-size boxes: the transit `Qs`,
    the straight line in, the lowering to RELEASE_CHECK_M over the glass, the release and the level back-out (its end
    is where the way home starts), then the approach as the one motion it runs as (join_approach). Only the lowering
    and the release may touch the glass; the empty back-out is held to it again."""
    pre, target, h = cand["pre"], cand["target"], cand["heading"]
    clear_min, tilt_max = cfg["clear_min"], cfg["tilt_max_deg"]
    R0 = model.fk(Qs[0])[:3, :3]
    worst = {}
    # each leg's route check runs here, once (not again inside the calls that make the leg)
    quiet = {k: v for k, v in cfg.items() if k != "check_actual"}

    def route(*legs):
        worst.update(check_route(model, checker, held, legs, clear_min, cfg.get("checkpoint", lambda: None)))

    _stage("pre-insert", check_line, model, [Qs[-1]], pre, pre, h, "the transit's end")
    tilt = check_tilt(model, [("transit", Qs, TRANSIT_STEP_DEG)], R0, tilt_max)
    route(("transit", Qs, True, True, False))
    line = _stage("line in", cavity_line, model, Qs[-1], target, quiet, "line in", True, "in")
    _stage("line in", check_line, model, line, pre, target, h, "line in")
    tilt = max(tilt, check_tilt(model, [("insert", line, LINE_STEP_DEG)], R0, tilt_max))
    end_off, end_turn = end_pose_error(model, line[-1], target, h)
    if end_off > END_TOL or end_turn > END_TOL_DEG:
        raise StageFailed("check", f"the line in ends {end_off * 100:.1f} cm / {end_turn:.1f} deg off the target")
    route(("line in", line, True, True, False))
    glass = floor_z + CONTAINER_BELOW  # the tool's height with the container's base on the glass
    zs, descent = _stage("descent", plan_descent, model, line[-1], glass + RELEASE_CHECK_M)
    if zs[-1] > glass + RELEASE_CHECK_M + PATH_STEP:
        raise StageFailed(
            "descent", f"the line down reaches tool z {zs[-1]:.3f}, not the release at {glass + RELEASE_CHECK_M:.3f}"
        )
    check_tilt(model, [("descent", descent, LINE_STEP_DEG)], R0, tilt_max)
    q_hold = descent[-1]
    back = plan_level_back_out(model, q_hold, pre)
    released = RELEASE_OPEN * GRIPPER_FULL_RAD
    route(
        ("descent", descent, True, True, True),
        ("release", [q_hold, q_hold], released, False, True),
        ("back-out", back, released, False, False),
    )
    check_self(
        model,
        [("transit", Qs), ("line in", line), ("descent", descent), ("back-out", back)],
        cfg.get("checkpoint", lambda: None),
    )
    down = _stage("descent", plan_descent, model, line[-1], glass - cfg["touch_below_m"])[1]
    approach = join_approach(model, checker, held, Qs, line, down, cfg, R0)
    return dict(
        line=line,
        descent=(zs, descent),
        approach=approach,
        out=np.asarray(back[-1], dtype=float),
        clearance=worst,
        tilt=tilt,
        end=(end_off, end_turn),
    )


def pull_out(model, q_from, pre, cfg, fingers):
    """The open hand (`fingers`, rad) out of the oven from q_from, on the container, to over the pre-insert pose `pre`:
    back all the way and up PULL_OUT_RISE over the first PULL_OUT_RISE_OVER, a curve that levels off, the hand never
    turning. Its joint waypoints, checked: the glass may be near only until it is up. Refused."""
    T = model.fk(q_from)
    a, quat = T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()
    back = np.r_[np.asarray(pre, dtype=float)[:2] - a[:2], 0.0]
    far = float(np.linalg.norm(back))
    over = min(PULL_OUT_RISE_OVER, far)

    def curve(s):
        return a + s / far * back + PULL_OUT_RISE * (1.0 - (1.0 - min(s / over, 1.0)) ** 2) * UP

    def steps(d):
        return max(1, int(np.ceil(d / LINE_STEP)))

    rise = np.linspace(0.0, over, steps(over) + 1)
    level = np.linspace(over, far, steps(far - over) + 1)[1:] if far > over else []
    qs = [np.asarray(q_from, dtype=float)]
    for s in [*rise[1:], *level]:
        q = model.ik(curve(s), quat, qs[-1], restarts=0, stay=0.01)
        if q is None or np.max(np.abs(wrap_deg(q - qs[-1]))) > max(3.0 * LINE_STEP / PATH_STEP, 3.0):
            raise Refused(f"back-out: the arm can't go straight back {s * 100:.0f} cm of {far * 100:.0f}")
        qs.append(q)
    for q in dense(qs, LINE_STEP_DEG):  # the IK's error, and the joints between its solutions
        p = model.fk(q)[:3, 3]
        off = float(np.linalg.norm(p - curve(float(np.clip((p - a) @ back / far, 0.0, far)))))
        if off > LINE_TOL:
            raise Refused(f"back-out: the hand would go {off * 100:.1f} cm off its way")
    up = len(rise)
    check_actual(cfg, "back-out", qs[:up], False, fingers, True)
    if len(qs) > up:
        check_actual(cfg, "back-out", qs[up - 1 :], False, fingers, False)
    return qs


def plan_level_back_out(model, q_from, pre):
    """From q_from (gripper open) the straight level line back out to above the pre-insert pose, at q_from's height,
    the hand's orientation kept: its joint waypoints, every pose checked to be on the line (not collision-checked).
    Raises StageFailed("back-out", ...)."""
    a = model.fk(q_from)[:3, 3]
    b = np.r_[np.asarray(pre, dtype=float)[:2], a[2]]
    line = _stage("back-out", plan_line, model, q_from, b - a, "back-out", step=LINE_STEP)
    _stage("back-out", check_line, model, line, a, b, None, "back-out")
    return line


# ---------------------------------------------------------------------------------------------
# The place on the arm: the search, the plan's summary, and running it.
# ---------------------------------------------------------------------------------------------
START_TOL_DEG = 1.0  # the arm must be this close (every joint) to where the checked transit starts
SETTLE_AFTER_S = 0.5  # take_out: after a move, before the arm's joints are read back


def cm(d):
    return round(float(d) * 100, 1)


def check_start(model, checker, held, q0, clear_min, checkpoint=lambda: None):
    """Where the arm holds the container now, against the true-size boxes: every candidate starts there, so too close
    here refuses all of them, at once."""
    try:
        check_route(model, checker, held, [("start", [q0], True, True, False)], clear_min, checkpoint)
    except StageFailed as error:
        raise Refused(
            f"{error.reason} where the arm is now: every plan starts here -- move the held container away from it, "
            "or the chair, and try again"
        ) from error


def refusal(attempts, cfg, oven, seconds=None):
    """Why no candidate passed, and what to change: each reason once, the most common first, with how many it stopped;
    then how to move the chair to the dock zone, when the oven is outside it."""
    counts = {}
    for a in attempts:
        reason = a["reason"].replace("back-out: back-out:", "back-out:").replace("line in: line in:", "line in:")
        counts[reason] = counts.get(reason, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: -item[1])  # stable: the earlier reason first among equals
    why = "; ".join(f"{reason} ({n} of {len(attempts)} tries)" for reason, n in ranked[:3])
    more = f"; and {len(ranked) - 3} other reasons" if len(ranked) > 3 else ""
    if (
        attempts
        and all("left_of_start" in a["reason"] for a in attempts if a["stage"] == "route")
        and any(a["stage"] == "route" for a in attempts)
    ):
        why = f"the way in goes left of where the arm starts, and it only moves right: {why}"
    head = "no way in found" if seconds is None else f"no way in found in {seconds:g} s"
    if not cfg.get("dock_check"):  # the dock zone doesn't hold here: no advice from it
        return f"{head}: {why or 'no candidate was finished'}{more}"
    advice = "move the chair a little"
    bounds = [cfg.get(f"dock_{axis}") for axis in dock_zone.AXES]
    if all(bounds):
        advice = dock_zone.assess((*oven.b0[:2], oven.yaw_deg), bounds)["advice"] or advice
    return (
        f"{head}: {why or 'no candidate was finished'}{more}. To fix: {advice[0].lower()}{advice[1:]}, then try again"
    )


def search_place(model, checker, q0, oven, cfg, log, held):
    """search_here, in plan_worker's process when that runs (the node starts it), else in this one."""
    from . import plan_worker

    seconds = float(cfg["plan_deadline_s"])
    # A running action's other threads (cameras, state, /tf) hold the interpreter lock up to this long each time this
    # one gives it up, which every numpy solve does: 5 ms by default, longer than the solve.
    switch = sys.getswitchinterval()
    sys.setswitchinterval(0.0002)
    try:
        if plan_worker.running():
            return plan_worker.search(model, checker, q0, oven, cfg, log, held, seconds)
        return search_here(
            model, checker, q0, oven, cfg, log, held, deadline=time.monotonic() + seconds, seconds=seconds
        )
    finally:
        sys.setswitchinterval(switch)


def search_here(model, checker, q0, oven, cfg, log, held, *, deadline, seconds):
    """The place's way in, from where the hand is: for each heading and each reach, straight to the pre-insert pose,
    straight in, down, and out again (_search); the first whose every check passes.

    The start's clearance is checked first (check_start): every candidate starts there. The search ends at `deadline`
    (time.monotonic(), `seconds` from its start) with why nothing passed so far."""
    attempts, t0 = [], time.monotonic()
    with planning_deadline(cfg, deadline):
        model.checkpoint = cfg["checkpoint"]
        try:
            check_start(model, checker, held, q0, cfg["clear_min"], cfg["checkpoint"])
            found = _search(model, checker, q0, oven, cfg, log, held, attempts)
        except PlanDeadline:
            log(f"planning: out of time, {len(attempts)} candidates tried in {time.monotonic() - t0:.1f} s")
            raise Refused(refusal(attempts, cfg, oven, seconds)) from None
        except Refused:
            log(f"planning: refused in {time.monotonic() - t0:.1f} s")
            raise
        finally:
            model.checkpoint = lambda: None
    log(f"planning: {'a plan' if found else 'nothing passed'}, {len(attempts)} tried, {time.monotonic() - t0:.1f} s")
    if found is None:
        raise Refused(refusal(attempts, cfg, oven))
    return found


BAND_SLACK_M = 0.001  # m, the carrying height kept this far over the lowest the checks accept


def carrying_band(model, held, q0, oven, clear_min):
    """(lowest, highest) tool height that keeps the hand and the held container clear_min off the glass and the
    ceiling, the hand pitched as at q0. Turning it about the vertical, all a heading does, changes neither."""
    from microwave_common import collision_world

    # hand_extent also measures cuRobo's spheres, which nothing here uses
    no_spheres = {collision_world.GRIPPER_PREFIX + "base_link": [(np.zeros(3), 0.0)]}
    extent = collision_world.hand_extent(model, q0, GRIPPER_FULL_RAD, no_spheres, sys.modules[__name__])
    return collision_world.tool_band(
        oven.floor_z,
        oven.b0[2] + microwave_detection.OPENING[1],
        extent,
        clear_min,
        carrying=True,
        payload_extent=held.extent(model.fk(q0)),
    )


def check_carried(checker, held, cand, clear_min):
    """The held container's clearance along the line in, from the hand's poses alone (no IK): refused here, no posture
    of the arm helps. The target first. StageFailed("route", ...)."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(cand["quat"]).as_matrix()
    at = 0.0
    while True:
        T[:3, 3] = cand["target"] - at * cand["heading"]
        d, pair = held.clearance(T, checker.bodies)
        if d < clear_min:
            raise StageFailed("route", f"line in clearance {d * 100:.1f} cm < {clear_min * 100:.1f} ({pair})")
        if at >= cand["insert_m"]:
            return
        at = min(cand["insert_m"], at + max(d - clear_min, 0.02))  # the hand only translates


def straight_in(model, q, oven, cand, max_left):
    """(the candidate, how far (m) its target was computed left of straight in). The chair is always left where the
    place needs no move to the left: the hand goes at most `max_left` (m) to the oven's left of where it is, whatever
    is computed (a detection a little off), and from there straight in along the oven's axis."""
    T = model.fk(q)
    now = T[:3, 3] + container_in_hand(T[:3, :3])[0]
    then = cand["target"] + container_in_hand(Rotation.from_quat(cand["quat"]).as_matrix())[0]
    left = float((then - now) @ oven.w)
    if left <= max_left:
        return cand, left
    target = cand["target"] - (left - max_left) * oven.w
    return {**cand, "target": target, "pre": target - cand["insert_m"] * cand["heading"]}, left


def _search(model, checker, q0, oven, c, log, held, attempts):
    """search_here's loop: (cand, plan, res, attempts) of the first candidate that passes, or None."""

    def failed(error, tag, **tried):
        attempts.append(dict(**tried, stage=getattr(error, "stage", "candidate"), reason=str(error)))
        log(f"{tag}: FAILED: {error}")

    lo, hi = carrying_band(model, held, q0, oven, c["clear_min"])
    if lo > hi:
        raise Refused(f"the hand and the held container do not fit the opening ({(lo - hi) * 100:.1f} cm too tall)")
    if c["above"] + oven.floor_z > hi:
        raise Refused("the carrying height is over the opening's ceiling band")
    lo = min(lo + BAND_SLACK_M, (lo + hi) / 2)
    log(f"carrying height: tool z {max(c['above'] + oven.floor_z, lo):.3f} (band ..{hi:.3f}) m")

    max_left, told = float(c["max_left_m"]), False
    for out in c["insert_out_m"]:
        for off in c["heading_offsets_deg"]:
            c["checkpoint"]()
            base = heading_pose(model, q0, oven, float(off), c["above"], c["closer"], float(out))
            base["target"][2] = max(base["target"][2], lo)
            base, left = straight_in(model, q0, oven, base, max_left)
            if left > max_left and not told:
                told = True
                log(f"the spot is {left * 100:.1f} cm left of straight in: going {max_left * 100:.1f} cm left at most")
            here = float((base["target"] - model.fk(q0)[:3, 3]) @ base["heading"])  # straight right of the hand
            distances = [d + float(c["pre_insert_back_m"]) for d in shared_planner.stand_offs(base["insert_m"])]
            if here > base["insert_m"]:
                distances = [here, *(d for d in distances if abs(d - here) > 0.02)]
            for distance in distances:
                tried = dict(insert_out_cm=cm(out), offset_deg=float(off), reach_m=distance)
                tag = f"reach {cm(distance):.0f} cm, heading {float(off):+.0f} deg"
                cand = {**base, "insert_m": distance, "pre": base["target"] - distance * base["heading"]}
                cand["insert_out_cm"] = cm(out)
                c["checkpoint"]()
                try:
                    check_carried(checker, held, cand, c["clear_min"])
                    plan = straight_transit(model, q0, cand["pre"], cand["quat"])
                    Qs = np.asarray(plan.q, dtype=float)
                    res = plan_place_in(model, checker, cand, Qs, oven.floor_z, c, held)
                except Refused as error:
                    failed(error, tag, **tried)
                    continue
                attempts.append(dict(**tried, stage="passed", reason=""))
                log(f"{tag}: passed every stage; joint travel {np.round(joint_travel_deg(Qs), 0).tolist()} deg")
                return cand, plan, res, attempts
    return None


def summarize(model, q0, loc, oven, world_info, boxes, cand, plan, res, attempts):
    """(the dry run's summary, the plan record written to state_dir) for the chosen heading."""
    Qs, ts, line = np.asarray(plan.q, dtype=float), np.asarray(plan.t, dtype=float), res["line"]
    zs = res["descent"][0]
    summary = dict(
        located=dict(
            point=np.round(oven.point, 3).tolist(),
            median_point=np.round(loc["point"], 3).tolist(),
            axis=np.round(oven.n, 3).tolist(),
            glass_z=round(oven.floor_z, 3),
            frames_used=loc["frames"],
            frames_detected=loc["detected"],
            spread_cm=cm(loc["spread_m"]),
            spread_deg=round(loc["spread_deg"], 1),
        ),
        world=dict(boxes=len(boxes), **world_info),
        heading=dict(offset_deg=cand["offset_deg"], vector=np.round(cand["heading"], 3).tolist()),
        insert_out_cm=cand["insert_out_cm"],
        target=np.round(cand["target"], 3).tolist(),
        pre_insert=np.round(cand["pre"], 3).tolist(),
        insert_cm=cm(cand["insert_m"]),
        clearance_cm={k: [cm(d), w] for k, (d, w) in res["clearance"].items()},
        max_tilt_deg=round(res["tilt"], 2),
        end_off_cm=cm(res["end"][0]),
        end_turn_deg=round(res["end"][1], 2),
        joint_change_deg=dict(
            transit=np.round(np.degrees(joint_delta(Qs[0], Qs[-1])), 1).tolist(),
            insert=np.round(np.degrees(joint_delta(line[0], line[-1])), 1).tolist(),
        ),
        joint_travel_deg=dict(
            transit=np.round(joint_travel_deg(Qs), 1).tolist(),
            insert=np.round(joint_travel_deg(line), 1).tolist(),
        ),
        joints_deg=dict(
            start=np.round(np.degrees(Qs[0]), 1).tolist(),
            pre_insert=np.round(np.degrees(Qs[-1]), 1).tolist(),
            target=np.round(np.degrees(np.asarray(line[-1])), 1).tolist(),
        ),
        duration_s=dict(approach=round(float(res["approach"]["t"][-1]), 1)),
        descent=dict(
            from_z=round(float(zs[0]), 3),
            to_z=round(float(zs[-1]), 3),
            meets_glass_z=round(oven.floor_z + CONTAINER_BELOW, 3),
        ),
        attempts=attempts,
    )
    record = dict(
        summary=summary,
        time=time.time(),
        joint_names=list(rammp_arm.JOINTS),
        start_q=q0,
        q=Qs,
        t=ts,
        q_insert=np.asarray(line),
        heading=cand["heading"],
        heading_offset_deg=cand["offset_deg"],
        quat=cand["quat"],
        target=cand["target"],
        pre=cand["pre"],
        insert_m=cand["insert_m"],
        floor_z=oven.floor_z,
        fit=loc["fit"],
        boxes=boxes,
        box=dict(
            side=BOX_SIDE,
            below=BOX_BELOW,
            above=BOX_ABOVE,
            reach=container_reach(model.fk(q0)[:3, :3]),
        ),
    )
    return summary, record


def run_place(arm, model, q0, oven, cand, cfg, ctx, log, res):
    """The checked place, on the arm (`res`: plan_place_in's result): over, in and down as one streamed motion, the
    force watched all the way; the container's touch on the glass ends it, or its end, touch_below_m under where the
    glass was seen. Then release_and_back_out. A stop on the way holds the container where the hand is."""
    from . import stream

    c, floor_z = cfg, oven.floor_z
    ready(arm)
    q_now = np.asarray(arm.raw_joints(), dtype=float)
    off = float(np.max(np.abs(wrap_deg(q_now - q0))))
    if off > START_TOL_DEG:
        raise Refused(f"the arm is {off:.1f} deg from where the plan starts (max {START_TOL_DEG:g}): re-plan")

    ctx.checkpoint()
    ctx.progress("approach", 0.0, pausable=False)
    run = res["approach"]
    log(f"approach: over, in and down in one motion, {run['t'][-1]:.1f} s")
    stages = [(0.0, stream.STOP_FORCE_N, False), (run["in_by"], float(c["touch_n"]), True)]
    try:
        stream.stream_joints(arm, model.fk, (run["t"], run["q"], run["qd"]), "approach", log, stages=stages)
        log("lowered as far as it goes without a touch")
    except stream.Touched as e:
        log(f"the container touched the glass ({e})")
    except (stream.Abort, ArmError) as e:  # ArmError: an e-stop, control taken, the stream closed
        raise Refused(f"STOPPED holding the container: {e}") from e
    z = float(model.fk(arm.raw_joints())[2, 3])
    believed = floor_z + CONTAINER_BELOW
    log(f"lowered to tool z {z:.3f}, {(believed - z) * 100:+.1f} cm under where the glass was expected")
    if z < believed - 0.001 and "lower_oven" in c:
        c["lower_oven"](believed - z)  # the hand is there, so the oven stands that much lower than it was seen
    not_home = release_and_back_out(arm, model, cand["pre"], c, ctx, log)
    log("Done: container placed.")
    return {"executed": True, "not_home": not_home}


# N off the force at its start: more on the way home stops it. Over the streams' 12 N: a long move's own pose changes
# and the chair's shake read up to 13-15 N (gen_1_5 2026-12-08); the driver's own contact stop only watches on gen_1_5
HOME_FORCE_N = 20.0
HOME_PLAN_S = 5.0  # s, cuRobo's way home is waited for at most this long, the hand still in the oven
HOME_BLEND_M = 0.03  # m, how far the hand may cut the corner between the pull-out and the way home
PULL_OUT_MAX_MPS = 0.15  # pull_out_speed at most: too fast already (2026-12-10)


def release_and_back_out(arm, model, pre, cfg, ctx, log):
    """Open to RELEASE_OPEN in place, then out (pull_out, at pull_out_speed) and home in one motion. cuRobo plans the
    way home while the gripper opens; without one the hand stays in front of the opening. Why it did not go home, or
    ""."""
    from concurrent.futures import ThreadPoolExecutor

    from . import stream

    c = cfg
    pre = np.asarray(pre, dtype=float)
    ctx.progress("open", 0.0, pausable=False)
    q = np.asarray(arm.raw_joints(), dtype=float)
    try:
        for opening in np.linspace((RELEASE_OPEN - RELEASE_TOL) * GRIPPER_FULL_RAD, GRIPPER_FULL_RAD, 24):
            check_actual(c, "opening", [q], True, float(opening), on_floor=True)
    except Refused as e:
        raise Refused(f"STOPPED in the oven, holding the container, not let go: {e}") from e
    ctx.checkpoint()
    fingers = RELEASE_OPEN * GRIPPER_FULL_RAD
    opening = None
    try:
        with ThreadPoolExecutor(1) as pool:  # the gripper takes a second: the way out is worked out meanwhile
            opening = pool.submit(open_to, arm, log, RELEASE_OPEN, ctx.checkpoint)
            try:
                back = pull_out(model, q, pre, c, fingers)
            except Refused as e:
                opening.result()
                raise Refused(f"STOPPED, gripper open, hand NOT backed out: {e}") from e
            t, qs, qd, _ = joined([timed_leg(model, back, float(c["pull_out_speed"]))], 0.0)
            out = SimpleNamespace(t=t, q=qs, qd=qd)
            # from where the pull-out really ends: a plan from where it was expected to would run shifted, unchecked
            home_joints, deadline = [float(v) for v in c["home_joints"]], time.monotonic() + HOME_PLAN_S
            way_home = arm.plan_to_joints(home_joints, out.q[-1], deadline=deadline)
            motion, stages, label, why = plan_home(arm, out, way_home, fingers, c, deadline, log)
            opening.result()
        aperture = float(arm.gripper_state().position)
        if not RELEASE_OPEN - RELEASE_TOL <= aperture <= RELEASE_OPEN + RELEASE_TOL:
            raise Refused(
                f"STOPPED in the oven: the gripper opened to {aperture:.2f}, not {RELEASE_OPEN:.2f} -- not backing out"
            )
        ctx.progress("back-out", 0.0, pausable=False)
        try:
            stream.stream_joints(arm, model.fk, motion, label, log, stages=stages)
        except (stream.Abort, ArmError) as e:
            raise Refused(f"STOPPED, gripper open, on the way out: {e}") from e
        return why
    finally:  # once let go, however it ends: the gripper holds nothing (a grab is refused while this says it does)
        if opening is not None and opening.done() and opening.exception() is None:
            if not ctx.write_world_state(gripper={"holding": None}):
                log("the world state's gripper.holding could not be cleared")


def plan_home(arm, out, home, fingers, cfg, deadline, log):
    """The pull-out `out` (t, q, qd) and on home (`home`: cuRobo's plan from its end), chained by cuRobo's blend, which
    cuts the corner between them where it and the checks allow; or the pull-out alone:
    ((t, q, qd), stream_joints' stages, what it is, why not home or "")."""
    from . import stream

    stages = [(0.0, stream.STOP_FORCE_N, False)]
    if home is None or not home.success or len(home.q) < 2:
        why = "no plan" if home is None else home.message
    else:
        scale = float(cfg["home_speed_scale"])
        for radius in (HOME_BLEND_M, 0.0):
            whole = arm.blend([out, home], [radius], speed_scale=[1.0, scale], deadline=deadline)
            if not whole.success or len(whole.q) < 2:
                why = f"blend: {whole.message}"
                continue
            t, q, qd = (np.asarray(a, dtype=float) for a in (whole.t, whole.q, whole.qd))
            home_from = t[-1] - (home.t[-1] - home.t[0]) / scale
            slow = max(1.0, float(np.abs(qd).max()) / JOINT_MAX_RADPS)
            try:
                check_actual(cfg, "out", q[t <= home_from], False, fingers, True)
                if "check_home" in cfg:
                    cfg["check_home"](q, fingers)
            except Refused as e:
                why = str(e)
                continue
            stages.append((home_from * slow + 0.2, HOME_FORCE_N, False))  # out of the oven
            return (t * slow, q, qd / slow), stages, "out and home", ""
    log(f"NOT going home, stopping in front of the opening: {why}")
    return (out.t, out.q, out.qd), stages, "out", why


def pull_back(arm, model, to_x, cfg, log):
    """The hand straight back the way it points, level, until its tool is at x = `to_x` (arm_mount): out of the
    microwave from wherever a place stopped in it. Streamed, so a touch stops it. Refused ("STOPPED ...")."""
    from . import stream

    q = np.asarray(arm.raw_joints(), dtype=float)
    T = model.fk(q)
    h = np.array([T[0, 2], T[1, 2], 0.0])
    if np.linalg.norm(h) < 0.7 or h[0] / np.linalg.norm(h) < 0.7:
        raise Refused("STOPPED: the hand isn't pointing forward, so straight back isn't known to be clear: jog it out")
    h /= np.linalg.norm(h)
    far = (T[0, 3] - to_x) / h[0]
    try:
        line = plan_line(model, q, -far * h, "pull back", step=LINE_STEP)
    except Refused as e:
        raise Refused(f"STOPPED where the hand is, it can't go straight back ({e}): jog it out") from e
    log(f"the hand may be inside the microwave: straight back {far * 100:.0f} cm first")
    t, qs, qd, _ = joined([timed_leg(model, line, cfg["stream_speed"])], 0.0)
    try:
        stream.stream_joints(arm, model.fk, (t, qs, qd), "pull back", log, stages=[(0.0, stream.STOP_FORCE_N, False)])
    except (stream.Abort, ArmError) as e:
        raise Refused(f"STOPPED on the way straight back: {e}") from e


def minjerk_timed(model, qs, min_jerk, n_inverse=2001):
    """A straight line's joints timed on the min-jerk clock (0..1): each waypoint at the time where the profile has
    covered its share of the line's length, so the tool moves by min-jerk along it."""
    qs = np.asarray(qs, dtype=float)
    p = np.array([model.fk(q)[:3, 3] for q in qs])
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = s / s[-1]
    x = np.linspace(0.0, 1.0, n_inverse)
    u = np.array([min_jerk(v)[0] for v in x])  # monotone 0 -> 1
    t = np.interp(s, u, x)
    keep = np.r_[True, np.diff(t) > 1e-9]  # strictly increasing times for the spline
    t, qs = t[keep], qs[keep]
    qd = np.gradient(qs, t, axis=0)
    qd[0] = qd[-1] = 0.0
    return SimpleNamespace(t=t, q=qs, qd=qd)


def ready(arm):
    """Refused unless the arm may be commanded now."""
    why = arm.not_ready()
    if why is not None:
        raise Refused(why)
