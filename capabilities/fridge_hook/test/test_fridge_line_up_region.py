"""fridge_hook.line_up_region: the line-up counts the chair lined up wherever the hook plan library hooked the handle
round the reference placement, and still steers to the reference. On ramms_ui_tools alone (no ROS, no camera), as
test_fridge_line_up.py: a chair offset from the reference, measuring the reference front moved by that offset."""

import math
import pickle
import re
from pathlib import Path

import numpy as np
import pytest

try:
    from ramms_ui_tools import render
    from ramms_ui_tools.parking import BACK, FORWARD, PARKED, Pose2D, Tolerance

    from fridge_hook import line_up as L
    from fridge_hook import line_up_region as R
    from fridge_hook import plan_library
except ImportError:  # the image's tests run without it
    L = None

pytestmark = pytest.mark.skipif(L is None, reason="ramms_ui_tools is not installed")
PKG = Path(__file__).resolve().parents[1]
LIBRARY = None if L is None else plan_library.read(PKG / "fridge_hook" / "hook_library.jsonl")["entries"]
REF = None if L is None else L.Front.from_det(L.REF)
T_BASE_ARM = None if L is None else L._T(*L.T_BASE_ARM_GEN15)
T_ARM_CAM = np.array(  # the 2026-12-09 20:08 open's wrist camera in arm_mount (test_fridge_line_up.py)
    [
        [-0.02197472, -0.46006169, 0.88761498, 0.26511636],
        [-0.99960537, 0.0256505, -0.0114523, -0.02623792],
        [-0.017499, -0.88751636, -0.4604438, 0.53199535],
        [0, 0, 0, 1],
    ]
)
K = np.array([[398.443, 0, 337.992], [0, 398.350, 203.154], [0, 0, 1]])
TOL = None if L is None else Tolerance(along=0.05, across=0.08, yaw_deg=6.0)


class Chair:
    """A chair at `pose` (base_link in odom = the reference's base_link) measuring the reference front from there;
    lined up by the library's region, or by the fixed box (`library` None)."""

    def __init__(self, pose, library=LIBRARY):
        self.pose, self.t = pose, 0.0
        self.guide = L.Guide(
            REF,
            T_BASE_ARM,
            T_ARM_CAM,
            K,
            (640, 400),
            TOL,
            odom=lambda: self.pose,
            clock=lambda: self.t,
            library=library,
        )

    def look(self, n=14, dt=0.1):
        for _ in range(n):
            T = np.linalg.inv(T_BASE_ARM) @ np.linalg.inv(L.planar(self.pose)) @ T_BASE_ARM
            self.guide.measured(REF.moved(T), self.guide.tracker.odom())
            self.t += dt
            view = self.guide.view()
        return view


def lined_up(pose, library=LIBRARY):
    return Chair(Pose2D(*pose), library).look().parking.state == PARKED


def test_at_the_reference_it_is_lined_up():
    assert lined_up((0.0, 0.0, 0.0))
    assert lined_up((0.0, 0.0, 0.0), library=None)


@pytest.mark.parametrize(
    "pose, why",
    [
        ((-0.06, 0.0, 0.0), "6 cm further back: the box asks for 5"),
        ((0.0, 0.09, 0.0), "9 cm to the left: the box asks for 8"),
        ((-0.07, 0.06, 0.0), "7 cm back and 6 cm to the left"),
    ],
)
def test_where_the_open_hooks_it_is_lined_up_though_the_box_said_no(pose, why):
    assert lined_up(pose), why
    assert not lined_up(pose, library=None), why


def test_closer_than_the_hook_fits_it_is_not_lined_up_though_the_box_said_yes():
    pose = (0.045, 0.0, 0.0)  # the handle 4.5 cm nearer: the library's hook pull doesn't plan there
    assert lined_up(pose, library=None)
    assert not lined_up(pose)


@pytest.mark.parametrize("pose", [(-0.13, 0.0, 0.0), (0.0, -0.08, 0.0), (0.0, 0.0, math.radians(10.0))])
def test_past_the_region_it_is_not_lined_up(pose):
    assert not lined_up(pose)  # 13 cm back is past WINDOW; 8 cm right and 10 deg turned left leave the region


@pytest.mark.parametrize("pose, kind", [((-0.30, 0.0, 0.0), FORWARD), ((0.10, 0.0, 0.0), BACK)])
def test_outside_it_steers_to_the_reference(pose, kind):
    view = Chair(Pose2D(*pose)).look()
    assert view.parking.state != PARKED
    assert view.parking.steps and view.parking.steps[0].kind == kind
    assert view.parking.zone.target == pytest.approx(R.placement_of(REF), abs=1e-6)  # the reference, not an edge


def test_the_reference_chair_sees_the_reference_placement():
    chair = Chair(Pose2D(0.0, 0.0, 0.0))
    chair.look()
    region = chair.guide._region()
    spot = chair.guide.model.region
    assert spot.placement(Pose2D(0.0, 0.0, 0.0), chair.guide.model_face) == pytest.approx(R.placement_of(REF), abs=1e-6)
    assert region.robust == pytest.approx(R.placement_of(REF))


def test_every_placement_it_counts_lined_up_is_one_the_library_hooked():
    by_z = R.slices(LIBRARY)
    region, z = R.region_for(by_z, REF.handle[2], T_BASE_ARM, L.FOOTPRINT, R.placement_of(REF))
    hooked = {(round(e["h"][0], 3), round(e["h"][1], 3), e["yaw"]) for e in by_z[z] if e.get("ok")}
    lo, hi = np.array([w[0] for w in R.WINDOW]), np.array([w[1] for w in R.WINDOW])
    for x, y, yaw in region.centres(region.feasible):
        on = (round(float(x), 3), round(float(y), 3), float(yaw))
        robot = any(abs(x - r[0]) <= 0.015 and abs(y - r[1]) <= 0.015 and abs(yaw - r[2]) <= 3 for r in R.ROBOT_OPENS)
        assert on in hooked or robot, on
        assert np.all(np.array([x, y, yaw]) >= lo) and np.all(np.array([x, y, yaw]) <= hi)


@pytest.mark.parametrize("bar_dz", [-0.04, 0.0, 0.015])  # looks that see the bar 0.30-0.35 m above arm_mount
def test_one_region_and_one_spot_whatever_bar_height_the_looks_see(bar_dz):
    chair = Chair(Pose2D(-0.30, 0.05, 0.0))
    for _ in range(14):
        T = np.linalg.inv(T_BASE_ARM) @ np.linalg.inv(L.planar(chair.pose)) @ T_BASE_ARM
        front = REF.moved(T)
        front = L.Front((front.handle[0], front.handle[1], front.handle[2] + bar_dz), front.normal, None, front.z)
        chair.guide.measured(front, chair.guide.tracker.odom())
        chair.t += 0.1
        view = chair.guide.view()
    assert view.parking.zone.target == pytest.approx(R.placement_of(REF), abs=1e-6)  # the ghost's spot
    assert chair.guide._region().data.meta["bar_z_m"] == 0.328


def test_the_bar_height_picks_the_library_slice():
    by_z = R.slices(LIBRARY)
    assert sorted(by_z) == [0.328, 0.368]
    assert R.data_for(by_z, 0.30)[1] == 0.328 and R.data_for(by_z, 0.36)[1] == 0.368


def test_the_words_use_the_regions_tolerance_there():
    view = Chair(Pose2D(-0.30, 0.0, 0.0)).look()
    assert view.tolerance == view.parking.zone.tolerance
    assert view.tolerance.along < TOL.along  # only 3.5 cm closer fits: the words ask for that


@pytest.mark.parametrize("guide", ("ghost_top", "ghost", "top", "gauges", "arrow"))
@pytest.mark.parametrize("pose", [(-0.12, -0.07, math.radians(-7)), (0, 0, 0), (-0.06, 0.0, 0.0)])
def test_every_style_draws(guide, pose):
    view = Chair(Pose2D(*pose)).look()
    ov = L.overlay(view, guide)
    pickle.dumps(ov)  # it goes to the feed's worker process
    frame = render(np.full((400, 640, 3), 128, np.uint8), ov, bgr=True, aspect=1.0, height=720)
    assert frame.shape == (720, 720, 3)


def test_the_floor_box_is_the_regions_box_round_the_reference():
    chair = Chair(Pose2D(-0.06, 0.0, 0.0))
    chair.look()
    box = chair.guide.box_W
    assert box is not None and box.contains(Pose2D(-0.06, 0.0, 0.0), L.FOOTPRINT)
    assert not box.contains(Pose2D(0.06, 0.0, 0.0), L.FOOTPRINT)  # in front: the hook doesn't fit


def test_it_is_on_by_default_and_the_node_passes_the_library():
    node = (PKG / "fridge_hook" / "node.py").read_text()
    fragment = (PKG / "rammp-alternative.yaml").read_text()
    assert '"line_up_region": True,' in node and "\n  line_up_region: true\n" in fragment
    assert re.search(r"library=self\._line_up_library\(\) if cfg\.get\(\"line_up_region\", True\) else None", node)


@pytest.mark.parametrize(
    "placement, lined",
    [
        ((0.881, -0.164, 0.0), True),  # 12-08 19:49: opened the door, 6.4 cm further out than the reference
        ((0.798, -0.052, -3.3), False),  # 12-09 02:35: the hook pull didn't plan (12 cm further left)
        ((0.817, -0.168, -1.7), True),  # 12-09 20:08: the reference
    ],
)
def test_the_robots_opens_are_where_the_region_says(placement, lined):
    region, _ = R.region_for(R.slices(LIBRARY), REF.handle[2], T_BASE_ARM, L.FOOTPRINT, R.placement_of(REF))
    assert bool(region.good(np.array(placement))) is lined
