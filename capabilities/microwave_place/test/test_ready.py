"""Get Ready for Microwave's planning (ready.py): what it refuses before anything moves. No hardware. Needs
capability_engine's imports (the arm test image)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

for path in ("capabilities/microwave_place", "capability_engine"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / path))
pytest.importorskip("rammp_arm")

from microwave_place import ready  # noqa: E402

START = np.asarray(ready.START_JOINTS)
HAND = Rotation.from_euler("y", 100, degrees=True)


def fk(q):
    """A stand-in arm: joints 1-3 move the hand 0.2 m a radian, joint 4 raises its nose, joint 7 rolls it."""
    d = np.asarray(q, dtype=float) - START
    R = Rotation.from_euler("y", -d[3]) * HAND * Rotation.from_euler("z", d[6])
    return np.array([0.55, 0.0, 0.35]) + 0.2 * d[:3], R


class Arm:
    def __init__(self, q, level=None, joints=None):
        self.q, self.level, self.joints, self.asked = np.asarray(q, dtype=float), level, joints, []

    def raw_joints(self):
        return self.q

    def plan_to_pose(self, pos, quat, start, hold):
        self.asked.append(("pose", np.asarray(pos), np.asarray(quat), hold))
        return self._plan(self.level)

    def plan_to_joints(self, goal, start):
        self.asked.append(("joints", np.asarray(goal)))
        return self._plan(self.joints)

    def _plan(self, end):
        if isinstance(end, str):
            return SimpleNamespace(success=False, message=end, q=[], t=[], qd=[])
        q = np.linspace(self.q, end, 11)
        return SimpleNamespace(success=True, message="", q=q, t=np.linspace(0.0, 2.0, 11), qd=np.zeros_like(q))


def plan(arm):
    return ready.plan(arm, fk, "level", lambda m: None)


def away(**joints):
    q = START.copy()
    for name, value in joints.items():
        q[int(name[1:]) - 1] += value
    return q


HELD = away(j1=-0.5, j2=0.4)  # held as after a grab, somewhere else
ROLLED = away(j1=-0.5, j7=0.6)  # the wrist rolled


def test_already_there_plans_nothing():
    arm = Arm(away(j1=np.radians(1.5)))
    assert plan(arm) == [] and arm.asked == []


def test_a_hand_that_may_be_inside_the_microwave_is_not_moved():
    arm = Arm(away(j1=0.3))  # 6 cm further out than the start
    with pytest.raises(ready.NotReady, match="maybe inside the microwave"):
        plan(arm)
    assert arm.asked == []


def test_a_level_hand_is_kept_level_then_every_joint_goes_to_the_start():
    arm = Arm(HELD, level=away(j5=0.3))  # cuRobo ends with another joint elsewhere
    legs = plan(arm)
    assert [name for name, _, _ in legs] == ["level move", "last joints"]
    (kind, pos, _, hold), *_ = arm.asked
    assert (kind, hold) == ("pose", "level") and np.allclose(pos, fk(START)[0])
    np.testing.assert_allclose(legs[-1][1].q[-1], START, atol=1e-6)


def test_a_turned_hand_goes_straight_to_the_starts_joints():
    arm = Arm(ROLLED, joints=START)
    assert [name for name, _, _ in plan(arm)] == ["all joints"]
    assert arm.asked[0][0] == "joints" and np.allclose(arm.asked[0][1], START)


@pytest.mark.parametrize(
    "start, ends, why",
    [
        (HELD, dict(level="IK_FAIL"), "cuRobo refused the level move .*IK_FAIL"),
        (HELD, dict(level=away(j1=0.2)), "ends 4.0 cm off the start"),
        (HELD, dict(level=away(j4=0.1)), "would tip the container 5.7 deg"),
        (HELD, dict(level=away(j5=1.0)), "bent another way .57 deg off"),
        (ROLLED, dict(joints="TRAJOPT_FAIL"), "cuRobo refused the move .*TRAJOPT_FAIL"),
        (ROLLED, dict(joints=away(j5=0.1)), "ends 5.7 deg off the start"),
    ],
)
def test_refused_before_anything_moves(start, ends, why):
    with pytest.raises(ready.NotReady, match=why):
        plan(Arm(start, **ends))
