"""body_layers.py: the planner's seat and person layers, and the arm's clearance from them on
gen_1_5's arm model. The loader runs anywhere with pyyaml; the clearance needs PyBullet and the
arm's meshes, so it runs in the arm test image:

    make test-arm ARGS=capabilities/fridge_peering_mode/test/test_body_layers.py
"""

from pathlib import Path

import numpy as np
import pytest

yaml = pytest.importorskip("yaml")
from fridge_peering_mode import body_layers as bl  # noqa: E402

URDF = Path(__file__).parent / "gen_1_5_arm.urdf"
MESHES = Path("/opt/ros/humble/share/kortex_description")
# gen_1_5 arm_presets.yaml presets.home
HOME = np.array([0.4711, -2.0048, 3.1208, -2.1846, 0.0614, -1.1793, 1.2785])
# the twin's seat box at the armrest (demo-twin ws11-fridge/h-gen15/layer_mebot_seat.yaml): the old
# scan's, 7 cm too far forward and 3 cm too low, dropped from the planner's seat on 12-01 (#216)
TWIN_SCAN_05 = bl.Box("seat/scan_05", (-0.25, -0.005, 0.275), (0.1801, 0.0451, 0.0451))
# the arm-side armrest pad as touched on the arm, 12-01 (rammp-deployments mebot_layers.yaml)
TRUE_PAD = ((-0.512, -0.060, 0.318), (-0.142, 0.045, 0.348))
MARGIN = 0.02


def by_name(boxes, name):
    return next(b for b in boxes if b.name == name)


def test_the_planners_layers():
    boxes = bl.load_boxes()
    names = [b.name for b in boxes]
    assert sum(n.startswith("seat/") for n in names) == 18  # "Config layer seat: 18 boxes"
    assert sum(n.startswith("person/") for n in names) == 4
    assert "gen_1_5/curobo" in bl.source() and "rammp-deployments@" in bl.source()
    # padded as cuRobo pads them (world_padding 0.02): the armrest's slab is then the measured pad,
    # in x and y exactly, over its whole 3 cm thickness
    a = by_name(boxes, "seat/armrest")
    lo, hi = np.subtract(a.centre, a.half), np.add(a.centre, a.half)
    np.testing.assert_allclose(lo[:2], TRUE_PAD[0][:2], atol=1e-4)
    np.testing.assert_allclose(hi[:2], TRUE_PAD[1][:2], atol=1e-4)
    assert lo[2] <= TRUE_PAD[0][2] and hi[2] >= TRUE_PAD[1][2]
    lap = by_name(boxes, "person/lap")
    np.testing.assert_allclose(lap.half, np.array([0.4320, 0.3557, 0.0804]) / 2 + 0.02)


def test_no_layer_is_no_check(tmp_path):
    with pytest.raises(OSError):
        bl.load_boxes(tmp_path)
    (tmp_path / "layer_mebot_seat.yaml").write_text(
        "layer: seat\nmeta: {padding_assumed_m: 0.02, frame: arm_mount}\nobstacles: []\n"
    )
    with pytest.raises(ValueError):
        bl.load_boxes(tmp_path, layers=("seat",))


@pytest.fixture(scope="module")
def arm():
    pytest.importorskip("pybullet")
    if not MESHES.exists():
        pytest.skip("needs the Kinova meshes (the arm test image)")
    from capability_engine import sim

    sim.reset_for_tests()
    pair = sim.make_sim(str(URDF))
    yield pair
    bl.forget()
    sim.reset_for_tests()


def test_home_is_clear_on_the_real_chair(arm):
    # the upper arm passes over the armrest: 3.0 cm from the (unmeasured, conservative) bracket
    # and 3.5 cm from the padded pad; 3.8 cm from the pad itself, unpadded
    ok, d, link, box = bl.clear_of_body([HOME], arm, MARGIN)
    assert ok and link == "arm_half_arm_2_link" and box == "seat/armrest_bracket"
    assert d == pytest.approx(0.030, abs=0.003)
    pad = bl.Box(
        "pad",
        tuple(np.mean(TRUE_PAD, axis=0)),
        tuple(np.subtract(TRUE_PAD[1], TRUE_PAD[0]) / 2),
    )
    assert bl.clear_of_body([HOME], arm, 0.0, boxes=[pad])[1] == pytest.approx(0.038, abs=0.003)


def test_the_twins_seat_box_holds_the_upper_arm_at_home(arm):
    # the twin's contact at home (half_arm_1_link on the seat): its old scan box, not the chair
    ok, d, link, box = bl.clear_of_body([HOME], arm, MARGIN, boxes=[TWIN_SCAN_05])
    assert not ok and d < 0.0 and link == "arm_half_arm_1_link" and box == "seat/scan_05"


@pytest.mark.parametrize(
    "joint, deg, box",
    [(1, -15.0, "seat/scan_01_0"), (0, -10.0, "seat/armrest_bracket")],
)
def test_the_upper_arm_flagged_within_the_margin(arm, joint, deg, box):
    # from home, the shoulder lowered (J2) onto the seat pan, or swung (J1) onto the armrest:
    # the path is refused at the waypoint where the upper arm comes within the margin
    path = []
    for k in range(int(abs(deg)) + 1):
        q = HOME.copy()
        q[joint] += np.radians(np.sign(deg) * k)
        path.append(q)
    assert bl.clear_of_body(path[:2], arm, MARGIN)[0]
    ok, d, link, where = bl.clear_of_body(path, arm, MARGIN)
    assert not ok and d < MARGIN
    assert link == "arm_half_arm_2_link" and where == box
    first = next(i for i, q in enumerate(path) if not bl.clear_of_body([q], arm, MARGIN)[0])
    assert 0 < first < len(path) - 1


def test_bodies_made_once(arm):
    import pybullet as pb

    c = arm[1].physics_client_id
    bl.clear_of_body([HOME], arm, MARGIN)
    n = pb.getNumBodies(physicsClientId=c)
    bl.clear_of_body([HOME, HOME], arm, MARGIN)
    assert pb.getNumBodies(physicsClientId=c) == n
