"""The floor box (floor_box.py) off the robot: the target from start_placement.json (from odom3d's box or the wrist's
face), fixed once and then moved by odometry alone, the words and the frame. Skipped without ramms_ui_tools (the image
has it)."""

import math
import pickle

import numpy as np
import pytest

try:
    from ramms_ui_tools.lineup import floorbox_overlay
    from ramms_ui_tools.parking import FAR, NO_POSE, PARKED, SETTLING, Face, Pose2D, Tolerance

    from microwave import floor_box as F
    from microwave import line_up as L
except ImportError:  # no ramms_ui_tools
    F = None

pytestmark = pytest.mark.skipif(F is None, reason="ramms_ui_tools not installed")

TOL = None if F is None else Tolerance(along=0.03, across=0.08, yaw_deg=6.0)
T_BASE_ARM = None if F is None else L._T(*L.T_BASE_ARM_GEN15)


def _start_door():
    """The door as the open saw it from the start placement, in base_link (the chair at the origin)."""
    m = L.start_placement()["measured_in_arm_base_m"]
    h = T_BASE_ARM @ np.r_[m["handle"], 1.0]
    n = m["door_outward_normal"]
    return Face(float(h[0]), float(h[1]), math.atan2(n[1], n[0]), 0.303, 0.3, "microwave")


def _box_face_for(door):
    """odom3d's box face that door_from_box turns into `door` (HANDLE_ON_BOX inverted)."""
    yaw = door.yaw - math.radians(F.DOOR_YAW_ON_BOX_DEG)
    out = np.array([math.cos(yaw), math.sin(yaw)])
    right = np.array([-out[1], out[0]])
    c = np.array([door.x, door.y]) - F.HANDLE_ON_BOX[0] * right - F.HANDLE_ON_BOX[1] * out
    return Face(float(c[0]), float(c[1]), yaw, 0.46, 0.29, "microwave")


def test_the_goal_is_where_the_start_placement_stood():
    g = F.goal_for(_start_door(), T_BASE_ARM)
    assert (g.x, g.y) == pytest.approx((0.0, 0.0), abs=0.005)  # the json's 1 mm / 0.1 deg rounding
    assert math.degrees(g.yaw) == pytest.approx(0.0, abs=0.2)


def test_the_handle_sits_on_the_box_by_the_calibration():
    door = F.door_from_box(Face(0.0, 0.0, 0.0, 0.46, 0.29, "microwave"))  # the face's normal along +x
    assert (door.x, door.y) == pytest.approx((F.HANDLE_ON_BOX[1], F.HANDLE_ON_BOX[0]))  # right of it = +y
    assert math.degrees(door.yaw) == pytest.approx(F.DOOR_YAW_ON_BOX_DEG)


def _scene(t):
    return F.scene_target([_box_face_for(_start_door())] * F.BOX_MEDIAN_N, T_BASE_ARM, TOL)


def _wrist(chair=None):
    """The wrist's face as start_placement's look saw it, the chair at `chair` (odom; None: the origin) when it
    looked."""
    chair = chair or Pose2D(0.0, 0.0, 0.0)
    width = L.start_front().door_span()[1]
    face = L.start_front().face(T_BASE_ARM, width).moved(chair)
    return F.wrist_target(face, T_BASE_ARM, width, TOL)


def test_the_wrist_goal_is_where_the_start_placement_stood():
    g = _wrist(Pose2D(1.0, 2.0, 0.5)).goal  # looked from there: the goal is there
    assert (g.x, g.y, g.yaw) == pytest.approx((1.0, 2.0, 0.5), abs=1e-6)


@pytest.mark.parametrize("make", ["scene", "wrist"])
def test_far_back_it_says_drive(make):
    p = (_scene([0.0]) if make == "scene" else _wrist()).update(Pose2D(-1.0, 0.0, 0.0))
    assert p.state == FAR
    assert p.box is not None  # the map draws the box


@pytest.mark.parametrize("make", ["scene", "wrist"])
def test_at_the_target_it_parks(make):
    t = [0.0]
    target = _scene(t) if make == "scene" else _wrist()
    target.clock = lambda: t[0]
    for _ in range(20):
        t[0] += 0.1
        p = target.update(Pose2D(0.0, 0.0, 0.0))
    assert p.state in (SETTLING, PARKED)
    assert p.distance == pytest.approx(0.0, abs=0.01)


def test_odometry_alone_moves_the_box():
    target = _wrist()
    goal = target.goal
    target.update(Pose2D(-0.5, 0.1, 0.2))
    assert target.goal == goal  # nothing re-measured: the target stays put in odom


def test_no_odometry_is_no_pose():
    assert _wrist().update(None).state == NO_POSE


@pytest.mark.parametrize("pose", [(-1.0, 0.3, 0.4), (-0.2, 0.0, 0.0), (0.0, 0.0, 0.0)])
def test_every_state_draws(pose):
    p = _wrist().update(Pose2D(*pose))
    pickle.dumps(floorbox_overlay(p, None, appliance="microwave", button=L.BUTTON_OPEN))  # the feed's worker process


def _rendered(state):
    """The floor box frame for a chair in `state`, rendered on a grey image (RGB)."""
    from ramms_ui_tools.parking import FloorZone
    from ramms_ui_tools.render import render

    t = [0.0]
    target = _wrist()
    target.clock = lambda: t[0]
    pose = Pose2D(0.0, 0.0, 0.0) if state == PARKED else Pose2D(-1.0, 0.0, 0.0)
    for _ in range(20):
        t[0] += 0.1
        p = target.update(pose)
    assert p.state == state
    zone = FloorZone(outline=((160, 250), (480, 250), (480, 380), (160, 380)), front=((160, 250), (480, 250)))
    ov = floorbox_overlay(p, F.zone_for(zone, p), appliance="microwave", button=L.BUTTON_OPEN)
    ov = pickle.loads(pickle.dumps(ov))  # drawn in the feed's worker process
    return render(np.full((400, 640, 3), 128, np.uint8), ov, bgr=False, aspect=1.0, height=720).astype(int)


def test_the_box_turns_green_once_parked():
    def green(img):  # the style's SUCCESS green: G well above R and B
        return int(np.sum((img[..., 1] > img[..., 0] + 50) & (img[..., 1] > img[..., 2] + 30)))

    assert green(_rendered(PARKED)) > 20 * green(_rendered(FAR)) + 500
