"""carry_targets curobo's geometry (level_path.pre_place) and its check of cuRobo's carry (check_planned_carry), on
the flatbot model in the arm test image:

    make test-arm ARM_CMD='python3 -m pytest -q -p no:cacheprovider capabilities/place_container/test'
"""

from pathlib import Path

import numpy as np
import pytest
from capability_engine import sim
from scipy.spatial.transform import Rotation

from place_container import level_path, plan

FLATBOT_URDF = Path("/fixtures/urdf/flatbot.urdf")
TABLE_Z = 0.198
SPOT = np.array([0.85, -0.10])
pytestmark = pytest.mark.skipif(not FLATBOT_URDF.exists(), reason="no flatbot model (run in the arm test image)")


@pytest.fixture(scope="module")
def model():
    sim.reset_for_tests()
    sim.make_sim(str(FLATBOT_URDF))
    yield plan.Model()
    sim.reset_for_tests()


def start(model, tilt_deg=0.0):
    """Joints holding the container 25 cm over the table short of the spot, hand straight out, tilted `tilt_deg`."""
    d = plan.approach_direction(SPOT)
    pos = plan.tool_above_spot(SPOT, TABLE_Z, 0.25, model.reach) - 0.10 * d
    quat = (Rotation.from_euler("y", tilt_deg, degrees=True) * Rotation.from_quat(plan.hand_orientation(d))).as_quat()
    for seed in ([0.067, -1.8971, -3.137, -2.2691, -0.211, -0.6831, 1.725], [0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57]):
        q = model.ik(pos, quat, seed)
        if q is not None:
            return q
    raise AssertionError("no IK for the test's start pose")


def test_pre_place_puts_the_container_over_the_spot_lower_from_over_the_table(model):
    q0 = start(model)
    heading = np.array([np.cos(np.radians(-30)), np.sin(np.radians(-30)), 0.0])
    pos, R = level_path.pre_place(model, q0, SPOT, TABLE_Z, heading, 0.06)
    tip = pos + R @ np.array([0.0, 0.0, model.tip_past_tool])  # the fingertips, at the lip
    centre = tip + plan.BOWL_RADIUS * heading
    np.testing.assert_allclose(centre[:2], SPOT, atol=1e-9)
    assert tip[2] - plan.BOWL_DEPTH == pytest.approx(TABLE_Z + 0.06)
    # the start's tilt kept, the hand turned about vertical to the heading
    up = level_path.up_in_tool(model.fk(q0)[:3, :3])
    assert level_path.tilt_from(R, up) == pytest.approx(0.0, abs=1e-3)  # deg; arccos near 1
    h = R[:, 2].copy()
    h[2] = 0.0
    np.testing.assert_allclose(h / np.linalg.norm(h), heading, atol=1e-9)


def test_check_planned_carry_passes_a_level_carry_and_reports_its_lowest_bottom(model):
    q0 = start(model)
    up = level_path.up_in_tool(model.fk(q0)[:3, :3])
    low, tilt = level_path.check_planned_carry(model, [q0], up, TABLE_Z, 0.05)
    assert low == pytest.approx(level_path.bottom_z(model, q0) - TABLE_Z, abs=1e-6)
    assert tilt == pytest.approx(0.0, abs=1e-3)


def test_check_planned_carry_refuses_the_container_dipping_toward_the_table(model):
    q0 = start(model)
    up = level_path.up_in_tool(model.fk(q0)[:3, :3])
    low = level_path.bottom_z(model, q0) - TABLE_Z
    with pytest.raises(plan.Refused, match="bottom"):
        level_path.check_planned_carry(model, [q0], up, TABLE_Z, low + 0.01)


def test_check_planned_carry_refuses_a_tilting_container(model):
    q0, q_tilted = start(model), start(model, tilt_deg=5.0)
    up = level_path.up_in_tool(model.fk(q0)[:3, :3])
    with pytest.raises(plan.Refused, match="tilt"):
        level_path.check_planned_carry(model, [q0, q_tilted], up, TABLE_Z, 0.0)
