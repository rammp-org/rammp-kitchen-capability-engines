"""fridge_hook.line_up: the chair's line-up guide's geometry, words and frames, on ramms_ui_tools alone (no ROS, no
camera): a chair offset from the reference placement, measured as the reference front moved by that offset. Skipped
where ramms_ui_tools isn't installed (each test on its own: a module-level skip ends pytest 6's whole collection)."""

import math
import pickle

import numpy as np
import pytest

try:
    from ramms_ui_tools import render
    from ramms_ui_tools.parking import FORWARD, NO_POSE, PARKED, Pose2D, Tolerance, offset

    from fridge_hook import line_up as L
except ImportError:  # the image's tests run without it
    L = None

pytestmark = pytest.mark.skipif(L is None, reason="ramms_ui_tools is not installed")
REF = None if L is None else L.Front.from_det(L.REF)
T_BASE_ARM = None if L is None else L._T(*L.T_BASE_ARM_GEN15)
# the 2026-12-09 20:08 open's wrist camera at its start pose in arm_mount, and its intrinsics (run 20261209_200800_open)
T_ARM_CAM = np.array(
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
    assert L.overlay(view).message == "Looking for the fridge"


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


def test_with_odom_the_first_look_draws_at_once_and_the_looks_go_on():
    chair = Chair(Pose2D(-0.10, 0.0, 0.0))
    assert chair.guide.view().parking.state == NO_POSE  # no look yet: nothing
    view = chair.look(1)
    assert view.parking.state != NO_POSE  # placed by the one look (12-10: the screen sat empty ~40 s otherwise)
    assert chair.guide.tracker.wants_looks  # ... not fixed: the next looks fix it


def test_standing_still_between_the_first_looks_keeps_the_first():
    chair = Chair(Pose2D(-0.10, 0.0, 0.0))
    _look_at(chair, Pose2D(-0.10, 0.0, 0.0))  # placed, not fixed
    tracker = chair.guide.tracker
    P = chair.pose
    tracker.watch(P, 0.0)
    tracker.watch(P, L.STILL_S + 1.0)  # still longer than STILL_S before the next look (a look takes ~2.3 s)
    assert len(tracker.pending) == 1 and tracker.wants_looks  # the first look kept
    _look_at(chair, Pose2D(-0.10, 0.0, 0.0))  # the second, agreeing: fixed
    assert not tracker.wants_looks


def test_unseen_says_why_nothing_is_shown():
    chair = Chair(Pose2D(-0.10, 0.0, 0.0))
    p = chair.guide.view().parking
    assert L._unseen(p, L.UNSEEN_AFTER - 1, 0) is None  # a miss or two: still looking
    assert L._unseen(p, L.UNSEEN_AFTER, 0) == (L.UNSEEN, ("unseen",))
    assert L._unseen(chair.look(1).parking, L.UNSEEN_AFTER + 5, 1) is None  # found it: the guide's own words


def test_two_looks_that_agree_fix_the_face():
    chair = Chair(Pose2D(-0.10, 0.0, 0.0))
    chair.look(2)
    assert chair.guide.tracker.face_W is not None and not chair.guide.tracker.wants_looks


def test_two_looks_that_disagree_wait_for_a_third():
    chair = Chair(Pose2D(-0.10, 0.0, 0.0))
    _look_at(chair, Pose2D(-0.10, 0.0, 0.0))
    first = chair.guide.tracker.face_W  # placed by the first look, not fixed
    _look_at(chair, Pose2D(-0.10 + 0.05, 0.0, 0.0))  # 5 cm apart: no fix yet
    assert chair.guide.tracker.face_W is first and chair.guide.tracker.wants_looks
    _look_at(chair, Pose2D(-0.10, 0.0, 0.0))  # agrees with the one before it: fixed
    assert not chair.guide.tracker.wants_looks


def test_a_re_fix_within_a_centimetre_moves_nothing():
    chair = Chair(Pose2D(-0.10, 0.0, 0.0))
    chair.look(2)
    before = chair.guide.tracker.face_W
    chair.guide.tracker.wants_looks = True  # as after standing still
    for _ in range(2):
        _look_at(chair, Pose2D(-0.10 - 0.008, 0.0, 0.0))  # 8 mm off: under REFIX_M
    assert chair.guide.tracker.face_W is before


def test_a_re_fix_glides_the_outline_instead_of_snapping():
    chair = Chair(Pose2D(-0.10, 0.0, 0.0))
    chair.look(2)
    chair.t += 1.0
    start = np.asarray(chair.guide.view().live_px[0])
    chair.guide.tracker.wants_looks = True
    for _ in range(2):
        _look_at(chair, Pose2D(-0.10 + 0.06, 0.0, 0.0))  # the face 6 cm off what odometry said
    first = np.asarray(chair.guide.view().live_px[0])  # the re-fix's first frame: still where it was
    chair.t += L.GLIDE_S / 2
    half = np.asarray(chair.guide.view().live_px[0])
    chair.t += L.GLIDE_S
    end = np.asarray(chair.guide.view().live_px[0])
    assert np.abs(first - start).max() < 1.0
    assert 0.2 < np.abs(half - start).max() / np.abs(end - start).max() < 0.8


@pytest.mark.parametrize("guide", ("ghost_top", "ghost", "top", "gauges", "arrow"))
@pytest.mark.parametrize("pose", [(-0.12, -0.07, math.radians(-7)), (0, 0, 0)])
def test_every_style_draws(guide, pose):
    view = Chair(Pose2D(*pose)).look()
    ov = L.overlay(view, guide)
    pickle.dumps(ov)  # it goes to the feed's worker process
    frame = render(np.full((400, 640, 3), 128, np.uint8), ov, bgr=True, aspect=1.0, height=720)
    assert frame.shape == (720, 720, 3)


def test_the_reference_is_the_door_square_ahead_with_its_hinge_on_the_left():
    f = REF.moved(T_BASE_ARM)
    assert f.normal[0] < -0.99  # toward the chair
    assert np.asarray(f.hinge)[1] > np.asarray(f.handle)[1]  # the hinge left of the handle
    assert REF.door_span()[1] == pytest.approx(L.DOOR_WIDTH_M, abs=1e-6)


def test_look_once_fits_the_handle_from_sam3s_instances():
    class Cam:
        def sam3_detect(self):
            return [(0.9, "mask", "handle")], {"rgb": 1, "K": 2, "depth_mm": 3, "base_T_cam": np.eye(4)}

    class Detector:
        def pick_handle_mask(self, instances, f):
            return instances[0][1]

        def detect(self, rgb, K, depth, base_T_cam, box=None, handle_mask=None):
            return {"handle": (0.8, -0.17, 0.33), "normal": (-1.0, 0.0, 0.0), "mask": handle_mask}

    det, f = L.look_once(Cam(), Detector())
    assert det["mask"] == "mask" and f["K"] == 2


def test_look_once_no_handle_without_a_mask():
    class Cam:
        def sam3_detect(self):
            return [], {"base_T_cam": np.eye(4)}

    assert L.look_once(Cam(), object())[0] is None
