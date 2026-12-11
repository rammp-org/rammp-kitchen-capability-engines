"""The floor box (floor_box.py) off the robot: the target from start_placement.json (from odom3d's box or the wrist's
face), fixed once and then moved by odometry alone, the words and the frame. Skipped without ramms_ui_tools (the image
has it)."""

import math
import pickle

import numpy as np
import pytest

try:
    from ramms_ui_tools.lineup import box_sentence, floorbox_overlay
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


# -- the close's floor box: back where the chair stood when the open took the handle


def _door_file(chair=(1.0, 2.0, 0.5)):
    """A door file as the open writes it (closed front in arm_mount, as start_placement's look saw it), with the chair's
    pose in odom at the grasp (None: an older open's, without it)."""
    m = L.start_placement()["measured_in_arm_base_m"]
    door = dict(
        closed_handle=m["handle"],
        closed_normal=m["door_outward_normal"],
        hinge=m["hinge_edge"],
        door_z=m["door_z"],
        door_open_deg=80.0,
    )
    if chair is not None:
        door[F.CHAIR_KEY] = list(chair)
    return door


def _close(chair=(1.0, 2.0, 0.5)):
    return F.close_target(_door_file(chair), T_BASE_ARM, L.start_front().door_span()[1], TOL)


def test_the_close_goal_is_where_the_open_grasped():
    t = _close()
    assert (t.goal.x, t.goal.y, t.goal.yaw) == pytest.approx((1.0, 2.0, 0.5))
    # the door on the map: the open's front moved with the chair, as the wrist's would have been
    w = _wrist(Pose2D(1.0, 2.0, 0.5)).door
    assert (t.door.x, t.door.y, t.door.yaw) == pytest.approx((w.x, w.y, w.yaw), abs=1e-6)


def test_no_close_target_without_the_chair_pose():
    assert _close(chair=None) is None  # an open from before the chair was saved
    assert F.close_target({F.CHAIR_KEY: [0.0, 0.0, 0.0]}, T_BASE_ARM, 0.3, TOL) is None  # no closed front


def test_the_close_parks_back_there_and_not_short_of_it():
    t = [0.0]
    target = _close()
    target.clock = lambda: t[0]
    back = target.goal * Pose2D(-0.15, 0.0, 0.0)  # 15 cm behind the open's spot
    assert target.update(back).state not in (SETTLING, PARKED)
    for _ in range(20):
        t[0] += 0.1
        p = target.update(target.goal)
    assert p.state == PARKED
    text, _ = box_sentence(p, "microwave", F.BUTTON_CLOSE, F.BUTTON_CLOSE_ANYWAY)
    assert text == "Parked at the microwave. Press Close the door."
    pickle.dumps(floorbox_overlay(p, None, appliance="microwave", button=F.BUTTON_CLOSE))


def test_the_floor_box_subscribes_on_its_own_scope_never_the_actions(monkeypatch):
    """#217 review: what the floor box subscribes to lives in the scope the node closes as it ends, so nothing of it
    runs while the open or close plans after it."""
    pytest.importorskip("rclpy")
    from types import SimpleNamespace

    from ramms_ui_tools import ros as uiros

    class Scope:
        def __init__(self):
            self.topics = []

        def create_subscription(self, msg_type, topic, callback, qos):
            self.topics.append(topic)

    class Engine:
        def create_action_subscription(self, *a, **k):
            raise AssertionError("subscribed for the whole action")

        def get_logger(self):
            return SimpleNamespace(info=print, warning=print)

    class Buffer:
        def lookup_transform(self, *a):
            raise LookupError("no TF")

    feed = SimpleNamespace(
        source=None, set_overlay=lambda f: None, start=lambda: None, stop=lambda: None, set_source=lambda m: None
    )
    monkeypatch.setattr(uiros, "overlay_feed", lambda ctx, **k: feed)
    ui = SimpleNamespace(
        show_overlay=lambda: True,
        hide_overlay=lambda: True,
        send=lambda *a, **k: True,
        _wait=lambda wanted, timeout: "close",
    )
    ctx = SimpleNamespace(progress=lambda *a, **k: None)
    cfg = {
        "scene_camera_info_topic": "/scene/info",
        "scene_color_topic": "/scene/color",
        "scene_detections_topic": "/dets",
    }
    scope = Scope()
    parked = F.run(
        Engine(),
        ctx,
        ui,
        Buffer(),
        cfg,
        TOL,
        5.0,
        print,
        _close(),
        button=F.BUTTON_CLOSE,
        anyway=F.BUTTON_CLOSE_ANYWAY,
        action="close",
        scope=scope,
    )
    assert parked is False  # no odom: not parked, Close anyway
    assert sorted(scope.topics) == ["/scene/color", "/scene/info"]
