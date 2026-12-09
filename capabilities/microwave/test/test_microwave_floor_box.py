"""The floor box (floor_box.py) off the robot: the target from start_placement.json, the handle on odom3d's box, the
words and the frame. Skipped without ramms_ui_tools (the image has it)."""

import math
import pickle

import numpy as np
import pytest

try:
    from microwave import floor_box as F
    from microwave import line_up as L
    from ramms_ui_tools.lineup import floorbox_overlay, hand_off_now
    from ramms_ui_tools.parking import FAR, NO_POSE, PARKED, SETTLING, Face, Pose2D, Tolerance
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


def _target(t):
    target = F.Target(T_BASE_ARM, TOL, clock=lambda: t[0])
    for _ in range(5):
        target.add(_box_face_for(_start_door()))
    return target


def test_far_back_it_says_drive_and_doesnt_hand_off():
    t = [0.0]
    p = _target(t).update(Pose2D(-1.0, 0.0, 0.0))
    assert p.state == FAR and not hand_off_now(p)
    assert p.box is not None  # the map draws the box


def test_at_the_target_it_hands_off():
    t = [0.0]
    target = _target(t)
    for _ in range(20):
        t[0] += 0.1
        target.add(_box_face_for(_start_door()))
        p = target.update(Pose2D(0.0, 0.0, 0.0))
    assert p.state in (SETTLING, PARKED)
    assert p.distance == pytest.approx(0.0, abs=0.01)
    assert F.shown(p, True).state != PARKED  # never "press Open the door" on the scene camera


def test_no_box_for_a_while_is_looking():
    t = [0.0]
    target = _target(t)
    t[0] += F.LOST_S + 0.1
    assert target.update(Pose2D(0.0, 0.0, 0.0)).state == NO_POSE


@pytest.mark.parametrize("pose", [(-1.0, 0.3, 0.4), (-0.2, 0.0, 0.0), (0.0, 0.0, 0.0)])
@pytest.mark.parametrize("stop", [False, True])
def test_every_state_draws(pose, stop):
    t = [0.0]
    p = _target(t).update(Pose2D(*pose))
    ov = floorbox_overlay(F.shown(p, stop), None, appliance="microwave", button=F.LOOK["label"], stop="Stop here" if stop else "")
    pickle.dumps(ov)  # drawn in the feed's worker process
