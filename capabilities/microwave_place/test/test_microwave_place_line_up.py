"""microwave_place.line_up: the chair's line-up guide's geometry, words and frames, on ramms_ui_tools alone (no ROS, no
camera): a chair offset from the reference placement, measured as the reference front moved by that offset. Skipped
where ramms_ui_tools isn't installed (each test on its own: a module-level skip ends pytest 6's whole collection)."""

import math
import pickle

import numpy as np
import pytest

try:
    from ramms_ui_tools import render
    from ramms_ui_tools.parking import FORWARD, NO_POSE, PARKED, Pose2D, Tolerance, offset

    from microwave_place import line_up as L
except ImportError:  # the image's tests run without it
    L = None

pytestmark = pytest.mark.skipif(L is None, reason="ramms_ui_tools is not installed")
REF = None if L is None else L.Front.from_fit(L.REF_FIT)
T_BASE_ARM = None if L is None else L._T(*L.T_BASE_ARM_GEN15)
# the scene camera at the reference parking (2026-12-09 23:08 UTC) in arm_mount, and its intrinsics
T_ARM_CAM = np.array(
    [
        [0.32262416, -0.10972866, 0.94014535, 0.1976],
        [-0.94456742, 0.02655919, 0.3272415, -0.6402],
        [-0.06087728, -0.99360668, -0.09507748, 0.3757],
        [0, 0, 0, 1],
    ]
)
K = np.array([[283.775, 0, 316.843], [0, 283.697, 196.451], [0, 0, 1]])
TOL = None if L is None else Tolerance(along=0.05, across=0.08, yaw_deg=6.0)


class Chair:
    """A chair at `pose` (base_link in odom = the reference's base_link), measuring the reference front from there."""

    def __init__(self, pose, odom=True):
        self.pose, self.t = pose, 0.0
        self.guide = L.Guide(
            REF,
            T_BASE_ARM,
            T_ARM_CAM,
            K,
            (640, 400),
            TOL,
            odom=(lambda: self.pose) if odom else (lambda: None),
            clock=lambda: self.t,
        )

    def look(self, n=8, dt=0.1):
        for _ in range(n):
            T = np.linalg.inv(T_BASE_ARM) @ np.linalg.inv(L.planar(self.pose)) @ T_BASE_ARM
            self.guide.measured(REF.moved(T), self.guide.tracker.odom())
            self.t += dt
            view = self.guide.view()
        return view


def test_spot_for_puts_the_goal_where_asked():
    face = REF.face(T_BASE_ARM)
    goal = Pose2D(0.1, -0.2, 0.3)
    got = L.spot_for(face, goal, TOL).goal(face, L.FOOTPRINT)
    assert (got.x, got.y, got.yaw) == pytest.approx((goal.x, goal.y, goal.yaw), abs=1e-9)


def test_at_the_reference_placement_it_says_lined_up():
    view = Chair(Pose2D(0.0, 0.0, 0.0)).look(12)  # parked once still settle_s after the lock
    assert view.parking.state == PARKED
    assert L.sentence(view.parking)[0].startswith("Lined up")


@pytest.mark.parametrize("odom", [True, False])
def test_short_of_the_placement_it_measures_the_offset(odom):
    pose = Pose2D(-0.10, 0.0, 0.0)
    view = Chair(pose, odom=odom).look()
    want = offset(pose, Pose2D(0, 0, 0), L.FOOTPRINT)
    assert view.parking.offset.ahead == pytest.approx(want.ahead, abs=1e-6)
    assert view.parking.offset.ahead < -0.09
    assert view.parking.steps[0].kind == FORWARD
    assert L.hint(view.parking.steps[0]) == "^ 10 cm forward"


def test_no_measurement_no_pose():
    chair = Chair(Pose2D(0, 0, 0))
    view = chair.guide.view()
    assert view.parking.state == NO_POSE
    assert L.overlay(view).message == "Looking for the microwave"


def test_without_odom_a_stale_measurement_is_no_pose():
    chair = Chair(Pose2D(-0.1, 0, 0), odom=False)
    chair.look(3)
    chair.t += L.CAMERA_FRESH_S + 0.1
    assert chair.guide.view().parking.state == NO_POSE


def test_the_live_outline_follows_the_chair_by_odometry_between_looks():
    chair = Chair(Pose2D(-0.10, 0.0, 0.0))
    before = chair.look()
    chair.pose = Pose2D(0.0, 0.0, 0.0)  # drove 10 cm forward, no new look yet
    after = chair.guide.view()
    a = np.asarray(before.live_px[0])
    b = np.asarray(after.live_px[0])
    t = np.asarray(after.target_px[0])
    assert np.abs(b - t).max() < 1.0  # now on the target
    assert np.abs(a - t).max() > 10.0


def test_with_odom_the_face_is_locked_after_the_first_looks():
    chair = Chair(Pose2D(-0.10, 0.0, 0.0))
    before = chair.look(L.LOCK_N)
    assert not chair.guide.tracker.wants_looks
    # a later look that sees the front 3 cm elsewhere (the estimator's drift) moves nothing: odometry alone does
    T = np.linalg.inv(T_BASE_ARM) @ np.linalg.inv(L.planar(Pose2D(-0.07, 0.0, 0.0))) @ T_BASE_ARM
    chair.guide.measured(REF.moved(T), chair.pose)
    after = chair.guide.view()
    assert after.parking.offset.ahead == pytest.approx(before.parking.offset.ahead, abs=1e-9)
    assert after.live_px == before.live_px


def _look_at(chair, seen):
    """One look from `chair` that sees the front as from base_link pose `seen` (odometry may disagree)."""
    T = np.linalg.inv(T_BASE_ARM) @ np.linalg.inv(L.planar(seen)) @ T_BASE_ARM
    chair.guide.measured(REF.moved(T), chair.pose)


def test_once_the_chair_is_still_the_face_is_taken_again():
    chair = Chair(Pose2D(-0.10, 0.0, 0.0))
    chair.look(L.LOCK_N)
    # drove 10 cm forward; odometry says 10, the chair really went 13 (wheel slip): the outline is 3 cm off
    chair.pose = Pose2D(0.0, 0.0, 0.0)
    tracker = chair.guide.tracker
    tracker.watch(chair.pose, chair.t)
    assert not tracker.wants_looks  # just stopped: no looks yet
    chair.t += L.STILL_S
    tracker.watch(chair.pose, chair.t)
    assert tracker.wants_looks  # still long enough: look again
    for _ in range(L.LOCK_N):
        _look_at(chair, Pose2D(0.03, 0.0, 0.0))
    assert not tracker.wants_looks
    chair.t += 1.0
    view = chair.guide.view()
    assert view.parking.offset.ahead == pytest.approx(0.03, abs=1e-6)  # the 3 cm, now seen


def test_the_shown_frame_is_drawn_at_its_own_pose_and_the_words_stay():
    chair = Chair(Pose2D(-0.10, 0.0, 0.0))
    before = chair.look()
    chair.pose = Pose2D(0.0, 0.0, 0.0)  # the chair is here now; the frame on screen was taken at -10 cm
    drawn = chair.guide.view(at=Pose2D(-0.10, 0.0, 0.0))
    assert drawn.live_px == before.live_px
    assert drawn.parking is chair.guide.parking  # the words are the loop's, not re-run for the frame


def test_with_odom_nothing_is_drawn_before_the_lock():
    chair = Chair(Pose2D(-0.10, 0.0, 0.0))
    view = chair.look(L.LOCK_N - 1)
    assert view.parking.state == NO_POSE and view.live_px is None


@pytest.mark.parametrize("guide", ("ghost_top", "ghost", "top", "gauges", "arrow"))
@pytest.mark.parametrize("pose", [(-0.12, -0.07, math.radians(-7)), (0, 0, 0)])
def test_every_style_draws(guide, pose):
    view = Chair(Pose2D(*pose)).look()
    ov = L.overlay(view, guide)
    pickle.dumps(ov)  # it goes to the feed's worker process
    frame = render(np.full((400, 640, 3), 128, np.uint8), ov, bgr=True, aspect=1.0, height=720)
    assert frame.shape == (720, 720, 3)


def test_the_reference_is_the_opening_ahead_facing_the_chair():
    f = REF.moved(T_BASE_ARM)
    assert f.normal[0] < -0.98  # out of the oven, toward the chair
    assert REF.handle == pytest.approx((0.943, 0.0405, 0.327), abs=1e-3)  # the opening's centre, arm_mount
    assert REF.door_span() == pytest.approx((-L.OPENING_W / 2, L.OPENING_W / 2))
    (outline,) = REF.lines()
    assert outline.shape == (5, 3)


def test_from_fit_none_without_a_fit():
    assert L.Front.from_fit(None) is None
    assert L.Front.from_fit({"opening_corners": [[0, 0, 0]] * 4, "insertion_axis": [0, 0, 1]}) is None


def test_the_reference_draws_on_the_scene_camera_inside_the_image():
    guide = L.Guide(REF, T_BASE_ARM, T_ARM_CAM, K, (640, 400), TOL, odom=lambda: None, clock=lambda: 0.0)
    (pts,) = guide.target_px
    uv = np.asarray(pts)
    assert ((uv[:, 0] > 0) & (uv[:, 0] < 640) & (uv[:, 1] > 0) & (uv[:, 1] < 400)).all()
