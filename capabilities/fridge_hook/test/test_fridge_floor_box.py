"""fridge_hook.floor_box: the line-up's floor_box view (the scene camera, a box on the floor where the chair has to be,
a map, the floor box's words), on ramms_ui_tools alone. The measurement is the line-up's own (test_fridge_line_up's
Chair: the reference front measured from an offset chair). Skipped where ramms_ui_tools isn't installed."""

import math
import pickle

import numpy as np
import pytest

try:
    from ramms_ui_tools import render
    from ramms_ui_tools.parking import NO_POSE, PARKED, Pose2D, Tolerance

    from fridge_hook import floor_box as FB
    from fridge_hook import line_up as L
except ImportError:  # the image's tests run without it
    FB = None

pytestmark = pytest.mark.skipif(FB is None, reason="ramms_ui_tools is not installed")
REF = None if FB is None else L.Front.from_det(L.REF)
T_BASE_ARM = None if FB is None else L._T(*L.T_BASE_ARM_GEN15)
TOL = None if FB is None else Tolerance(along=0.05, across=0.08, yaw_deg=6.0)
# the 2026-12-09 20:08 open's wrist camera at its start pose in arm_mount and its intrinsics (as test_fridge_line_up)
T_ARM_CAM = np.array(
    [
        [-0.02197472, -0.46006169, 0.88761498, 0.26511636],
        [-0.99960537, 0.0256505, -0.0114523, -0.02623792],
        [-0.017499, -0.88751636, -0.4604438, 0.53199535],
        [0, 0, 0, 1],
    ]
)
K_WRIST = np.array([[398.443, 0, 337.992], [0, 398.350, 203.154], [0, 0, 1]])


class Chair:
    """A chair at `pose` (base_link in odom = the reference's base_link) measuring the reference front from there, with
    the line-up's own Guide (test_fridge_line_up's)."""

    def __init__(self, pose):
        self.pose, self.t = pose, 0.0
        self.guide = L.Guide(
            REF, T_BASE_ARM, T_ARM_CAM, K_WRIST, (640, 400), TOL, odom=lambda: self.pose, clock=lambda: self.t
        )

    def look(self, n=8, dt=0.1):
        view = None
        for _ in range(n):
            T = np.linalg.inv(T_BASE_ARM) @ np.linalg.inv(L.planar(self.pose)) @ T_BASE_ARM
            self.guide.measured(REF.moved(T), self.guide.tracker.odom())
            self.t += dt
            view = self.guide.view()
        return view


# gen_1_5's scene camera, roughly: 0.88 m up over base_link, looking ahead and 35 deg down (optical: z ahead, x right)
K_SCENE = np.array([[390.0, 0, 320.0], [0, 390.0, 200.0], [0, 0, 1]])


def cam_in_odom(pose, up=0.88, pitch_deg=35.0):
    """The scene camera (optical frame) in odom for a chair at `pose`."""
    c, s = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    R_base_cam = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float) @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R_base_cam, [0.3, 0.0, up]
    return L.planar(pose) @ T


def scene_frame(pose, parking, goal):
    box = FB.floor_box(goal, TOL, L.FOOTPRINT)
    return FB.overlay(parking, box, pose, np.linalg.inv(cam_in_odom(pose)), K_SCENE, L.BUTTON_OPEN)


def test_the_box_is_the_chair_at_the_reference_grown_by_the_tolerance():
    chair = Chair(Pose2D(0.0, 0.0, 0.0))
    chair.look()
    goal = chair.guide.goal_W
    assert goal is not None and abs(goal.x) < 1e-6 and abs(goal.y) < 1e-6 and abs(goal.yaw) < 1e-6
    box = FB.floor_box(goal, TOL, L.FOOTPRINT)
    assert box.goal == goal and box.contains(goal, L.FOOTPRINT)
    # the tolerance's slack on every side: within it, in; a chair 20 cm short or 15 deg turned, out
    assert box.contains(Pose2D(-0.9 * TOL.along, 0.0, 0.0), L.FOOTPRINT)
    assert not box.contains(Pose2D(-0.20, 0.0, 0.0), L.FOOTPRINT)
    assert not box.contains(Pose2D(0.0, 0.0, math.radians(15)), L.FOOTPRINT)


@pytest.mark.parametrize("pose", [(0.0, 0.0, 0.0), (-0.35, 0.10, math.radians(-12)), (-1.2, -0.3, math.radians(20))])
def test_the_view_draws_and_pickles(pose):
    chair = Chair(Pose2D(*pose))
    view = chair.look()
    ov = scene_frame(Pose2D(*pose), view.parking, chair.guide.goal_W)
    pickle.dumps(ov)  # it goes to the feed's worker process
    frame = render(np.full((400, 640, 3), 128, np.uint8), ov, bgr=True, aspect=1.0, height=720)
    assert frame.shape == (720, 720, 3)


def test_parked_at_the_reference_the_words_say_press_open():
    view = Chair(Pose2D(0.0, 0.0, 0.0)).look(n=20)
    assert view.parking.state == PARKED
    text, _key = FB.sentence(view.parking, L.BUTTON_OPEN, L.BUTTON_ANYWAY)
    assert "Parked" in text and L.BUTTON_OPEN in text


def test_short_of_the_box_the_words_say_how_to_drive():
    view = Chair(Pose2D(-0.4, 0.0, 0.0)).look()
    assert view.parking.state not in (PARKED, NO_POSE)
    text, _key = FB.sentence(view.parking, L.BUTTON_OPEN, L.BUTTON_ANYWAY)
    assert "box" in text.lower()


def test_before_the_front_is_fixed_it_looks_for_the_fridge():
    chair = Chair(Pose2D(0.0, 0.0, 0.0))
    view = chair.guide.view()
    assert view.parking.state == NO_POSE and chair.guide.goal_W is None
    ov = FB.overlay(view.parking, None, None, None, None, L.BUTTON_OPEN)
    frame = render(np.full((400, 640, 3), 128, np.uint8), ov, bgr=True, aspect=1.0, height=720)
    assert frame.shape == (720, 720, 3)


def test_the_line_ups_box_overlay_builds_its_box_once_per_goal():
    chair = Chair(Pose2D(-0.2, 0.0, 0.0))
    view = chair.look()
    scene = {"K": K_SCENE, "box": None, "goal": None}
    T = cam_in_odom(Pose2D(-0.2, 0.0, 0.0))

    class Src:
        class header:  # noqa: N801 -- a message's header
            frame_id, stamp = "scene_camera_color_optical_frame", None

    ov = L._box_overlay(view.parking, chair.guide.goal_W, TOL, scene, Src, Pose2D(-0.2, 0.0, 0.0), lambda *a: T)
    first = scene["box"]
    L._box_overlay(view.parking, chair.guide.goal_W, TOL, scene, Src, Pose2D(-0.2, 0.0, 0.0), lambda *a: T)
    assert first is not None and scene["box"] is first
    pickle.dumps(ov)


def test_floor_box_is_a_line_up_style():
    assert "floor_box" in L.STYLES
