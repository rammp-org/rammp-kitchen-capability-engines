"""floor.py: no joint path takes the hand, or what it holds, under the floor. On gen_1_5's chain with stand-in collision
shapes (a box per hand link, a ball per arm link; the real meshes aren't in the repo)."""

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from capability_engine import sim
from scipy.spatial.transform import Rotation

from grab_container import floor

URDF = (Path(__file__).parent / "gen_1_5_arm.urdf").read_text()
BALL = '<collision><geometry><sphere radius="0.05"/></geometry></collision>'
BOX = '<collision><geometry><box size="0.06 0.06 0.06"/></geometry></collision>'
HAND = ("arm_bracelet_link", "arm_robotiq_85_base_link", "arm_robotiq_85_left_finger_tip_link")
# reaching out level over a table; J2 tips the whole arm, so more of it lowers the hand
OUT = np.radians([0.0, -42.8, 179.8, -132.1, 1.3, 19.3, -1.3])
CONTAINER = (0.75, 0.0, 0.2)


def lower(deg):
    return OUT + np.radians([0.0, deg, 0.0, 0.0, 0.0, 0.0, 0.0])


@pytest.fixture(autouse=True, scope="module")
def arm(tmp_path_factory):
    text = re.sub(r"<(visual|collision)\b.*?</\1>", "", URDF, flags=re.S)
    for link in (*HAND, *floor.ARM_LINKS):
        shape = BOX if link in HAND else BALL
        text, n = re.subn(rf'(<link name="{link}"\s*)(?:/>|>(.*?)</link>)', rf"\1>{shape}</link>", text, flags=re.S)
        assert n == 1, link
    path = tmp_path_factory.mktemp("floor") / "arm.urdf"
    path.write_text(text)
    sim.reset_for_tests()
    sim.make_sim(str(path))
    yield
    sim.reset_for_tests()


@pytest.fixture(autouse=True)
def model(arm, monkeypatch):
    made = sim._SIM
    monkeypatch.setattr(floor.sim, "make_sim", lambda: made)


def test_more_shoulder_lowers_the_hand():
    z = [floor.hand_low(lower(d), 0.0)[0] for d in (0, 5, 10)]
    assert z[0] > z[1] > z[2]


def test_a_path_over_the_floor_passes_and_one_under_it_is_refused():
    z = floor.hand_low(lower(5), 0.0)[0]
    with floor.Floor(z, CONTAINER) as f:
        assert f.check([OUT, lower(4)], 0.0, "the way") > z
        with pytest.raises(floor.TooLow, match=r"the way would take the gripper down to .* \(the table\)"):
            f.check([OUT, lower(10)], 0.0, "the way")


def test_a_dip_between_two_far_samples_is_seen():
    """Both ends over the floor, the dip only between them."""
    down = floor.hand_low(lower(15), 0.0)[0]
    ends = floor.hand_low(OUT, 0.0)[0]
    with floor.Floor((down + ends) / 2, CONTAINER) as f:
        f.check([OUT], 0.0, "the start")
        with pytest.raises(floor.TooLow):
            f.check([OUT, lower(15), OUT], 0.0, "the way")
    assert len(floor._dense([OUT, lower(15)])) >= 15 / floor.STEP_DEG


def test_a_path_that_starts_under_the_floor_may_only_rise():
    z = floor.hand_low(OUT, 0.0)[0]
    with floor.Floor(z, CONTAINER) as f:
        f.check([lower(6), OUT], 0.0, "back up")
        with pytest.raises(floor.TooLow):
            f.check([lower(6), lower(9), OUT], 0.0, "down first")


def test_the_hand_beside_the_chair_is_not_held_to_the_floor():
    """Behind HAND_X_MIN_M there is no table: the arm's own home is low there."""
    behind = OUT + np.radians([180.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert floor.hand_low(behind, 0.0) == (np.inf, "")


def test_the_held_container_counts():
    hand = floor.hand_low(OUT, 1.0)[0]
    scene, rb = sim._SIM
    R = Rotation.from_quat(sim.tool_pose(scene, rb, OUT)[1]).as_matrix()
    held = floor.held_points(R)
    with floor.Floor(-1.0, CONTAINER) as f:
        z, what = f.low(OUT, 1.0, held)
        assert what == "the container" and z < hand


def test_a_move_the_driver_plans_is_cancelled_once_the_arm_is_under_the_floor_and_going_down():
    z = floor.hand_low(lower(5), 0.0)[0]
    poses = iter([OUT, lower(4), lower(9)])

    class Arm:
        def __init__(self):
            self.polls = []

        def joint_states(self):
            return SimpleNamespace(position=next(poses))

        def _run_goal(self, name, monitor=None):
            while not monitor():
                self.polls.append(1)

    arm = Arm()
    with floor.Floor(z, CONTAINER) as f, floor.Watch(arm, f, 0.0) as watch:
        arm._run_goal("home")
    assert len(arm.polls) == 2 and "under the" in watch.why
    assert "_run_goal" not in vars(arm)  # the arm's own again
