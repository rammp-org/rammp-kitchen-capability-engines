"""Get Ready for Microwave: every joint to where microwave_place starts (straight ahead, right of the open door, the
hand nose-down as a grab leaves it, so a container grabbed level stays level). The gripper is never touched: it stays
shut.

Planned and checked before anything moves, by cuRobo:
  - the hand already held as at the start (after a grab): level all the way (HOLD_LEVEL), then every joint the last
    few degrees to START_JOINTS;
  - the hand turned some other way (the wrist rolled at home): straight to START_JOINTS, all joints.

The same file in microwave_place and grab_container, whose buttons both run it.
"""

from types import SimpleNamespace

import numpy as np
import rammp_arm
from scipy.spatial.transform import Rotation

START_JOINTS = (0.00406, -0.74747, 3.13734, -2.30627, 0.02287, 0.33727, -0.02323)  # rad, arm_joint_1..7
END_TOL_DEG = 2.0  # there: every joint within this of START_JOINTS
TOOL_TOL_M = 0.01  # the level move's end within this of the hand's place at the start
HELD_DEG = 12.0  # the hand's tilt and roll within this of the start's: held as after a grab, kept level
TIP_MAX_DEG = 2.0  # the level move tips the container at most this
LAST_JOINT_DEG = 45.0  # the last leg: no joint turns more than this
LAST_HAND_M = 0.05  # ... and the hand stays within this
LAST_SPEED_SCALE = 0.25  # x rammp_arm.JOINT_SPEED
# m: the hand further out in front (arm_mount x) than at the start by this may be inside the microwave. At the start the
# container is just outside the nearest opening a place can be made in: from there it fits in front of it.
REACHING_PAST_M = 0.04
CONTINUOUS = (0, 2, 4, 6)


class NotReady(Exception):
    """Refused before anything moved, with the reason."""


def _delta(a, b):
    """b - a (rad), the continuous joints the short way round."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    for j in CONTINUOUS:
        d[j] = (d[j] + np.pi) % (2 * np.pi) - np.pi
    return d


def off_deg(q):
    """The joint furthest from START_JOINTS (deg)."""
    return float(np.degrees(np.max(np.abs(_delta(q, START_JOINTS)))))


def reaching(fk, q):
    """Whether the hand is out in front, where it may be inside the microwave: only a straight line back is safe."""
    return float(fk(q)[0][0]) > pulled_back_x(fk) + REACHING_PAST_M


def pulled_back_x(fk):
    """How far out in front (m, arm_mount x) the hand is at the start: pulled back to there, it is out of the oven."""
    return float(fk(np.asarray(START_JOINTS, dtype=float))[0][0])


def _heading(R):
    h = R.as_matrix()[:2, 2]
    if np.linalg.norm(h) < 1e-3:
        return None
    return float(np.arctan2(h[1], h[0]))


def plan(arm, fk, hold_level, log):
    """[(name, trajectory with t/q/qd, speed scale)], nothing moved; [] when already there. `fk`: joints -> the
    tool's (position, Rotation) in arm_mount. NotReady with the reason."""
    q_now = np.asarray(arm.raw_joints(), dtype=float)
    if off_deg(q_now) <= END_TOL_DEG:
        log("get ready: already at the start")
        return []
    if reaching(fk, q_now):
        raise NotReady("the hand is reaching out in front, maybe inside the microwave: bring it straight back first")
    start = np.asarray(START_JOINTS, dtype=float)
    R_now, (at, R_start) = fk(q_now)[1], fk(start)
    h_now = _heading(R_now)
    turn = 0.0 if h_now is None else _heading(R_start) - h_now
    R_kept = Rotation.from_rotvec([0.0, 0.0, turn]) * R_now
    held = np.degrees((R_kept * R_start.inv()).magnitude())
    if held > HELD_DEG:
        log(f"get ready: the hand is turned {held:.0f} deg from how it carries: all joints straight to the start")
        plan_ = arm.plan_to_joints(start, q_now)
        if not plan_.success or len(plan_.q) < 2:
            raise NotReady(f"cuRobo refused the move to the microwave start ({plan_.message})")
        if off_deg(plan_.q[-1]) > END_TOL_DEG:
            raise NotReady(f"cuRobo's plan ends {off_deg(plan_.q[-1]):.1f} deg off the start")
        return [("all joints", plan_, float(rammp_arm.GO_TO_SPEED_SCALE))]
    up = R_now.inv().apply([0.0, 0.0, 1.0])  # the container's up, in the hand
    level = arm.plan_to_pose(at, R_kept.as_quat(), q_now, hold_level)
    if not level.success or len(level.q) < 2:
        raise NotReady(f"cuRobo refused the level move to the microwave start ({level.message})")
    q_end = np.asarray(level.q[-1], dtype=float)
    miss = float(np.linalg.norm(fk(q_end)[0] - at))
    if miss > TOOL_TOL_M:
        raise NotReady(f"cuRobo's level move ends {miss * 100:.1f} cm off the start")
    tip = max(float(np.degrees(np.arccos(np.clip(fk(q)[1].apply(up)[2], -1.0, 1.0)))) for q in level.q)
    if tip > TIP_MAX_DEG:
        raise NotReady(f"cuRobo's level move would tip the container {tip:.1f} deg (at most {TIP_MAX_DEG:.0f})")
    legs = [("level move", level, float(rammp_arm.GO_TO_SPEED_SCALE))]
    d = _delta(q_end, start)
    if np.degrees(np.max(np.abs(d))) > LAST_JOINT_DEG:
        raise NotReady(
            f"cuRobo's level move ends with the arm bent another way ({np.degrees(np.max(np.abs(d))):.0f} deg off)"
        )
    timed = rammp_arm.joint_trajectory(q_end, [q_end + d * k / 20 for k in range(1, 21)], speed_scale=LAST_SPEED_SCALE)
    if timed is not None:
        t, qs, qds = (np.asarray(a, dtype=float) for a in timed)
        strays = max(float(np.linalg.norm(fk(q)[0] - at)) for q in qs)
        if strays > LAST_HAND_M:
            raise NotReady(
                f"the last joints would move the hand {strays * 100:.1f} cm (at most {LAST_HAND_M * 100:.0f})"
            )
        legs.append(("last joints", SimpleNamespace(t=t, q=qs, qd=qds), 1.0))
        log(
            f"get ready: cuRobo held level (tipped at most {tip:.1f} deg), {level.t[-1]:.1f} s at full speed, then "
            f"every joint the last {np.degrees(np.max(np.abs(d))):.0f} deg or less ({t[-1]:.1f} s), the hand within "
            f"{strays * 100:.1f} cm"
        )
    return legs
