"""fridge_hook.close_line_up: the floor box that parks the chair for close_base, on ramms_ui_tools alone (no ROS, no
camera): a fridge fixed in odom, looked at (close_base's find_door dict, arm_mount) from a chair at some pose. Skipped
where ramms_ui_tools isn't installed (each test on its own: a module-level skip ends pytest 6's whole collection)."""

import math
import pickle

import numpy as np
import pytest

try:
    from ramms_ui_tools.lineup import box_zone, floorbox_overlay
    from ramms_ui_tools.parking import FAR, NEAR, NO_POSE, PARKED, Face, FloorZone, Pose2D, Tolerance

    from fridge_hook import close_line_up as C
    from fridge_hook.line_up import planar
except ImportError:  # the image's tests run without it
    C = None

pytestmark = pytest.mark.skipif(C is None, reason="ramms_ui_tools is not installed")
T_BASE_ARM = None if C is None else C._T(0.077, 0.344, 0.0)
TOL = None if C is None else Tolerance(along=0.05, across=0.05, yaw_deg=4.0)
# the fridge in odom: its hinge, and the cabinet front's heading into the fridge
FRIDGE = (2.0, 1.0, math.radians(30.0))


def door_seen(pose):
    """close_base's look (find_door's keys the guide reads, arm_mount) of FRIDGE from base_link at `pose` (odom)."""
    arm = pose * C._pose(T_BASE_ARM)
    f = arm.inverse() * Pose2D(*FRIDGE)
    into = np.array([math.cos(f.yaw), math.sin(f.yaw)])
    return {"hinge": [f.x, f.y], "front_n": [-into[0], -into[1], 0.0]}


class Chair:
    def __init__(self, pose, holding=False):
        self.pose, self.t = pose, 0.0
        self.guide = C.Guide(C.TARGETS[holding], T_BASE_ARM, TOL, odom=lambda: self.pose, clock=lambda: self.t)

    def look(self, n=4):
        for _ in range(n):
            if self.guide.wants_looks():
                self.guide.measured(door_seen(self.pose), self.pose)
            self.t += 0.1
            p = self.guide.update(self.pose)
        return p

    def wait(self, s=1.0):
        for _ in range(int(s / 0.1)):
            self.t += 0.1
            p = self.guide.update(self.pose)
        return p


def test_the_front_and_the_hinge_round_trip():
    door = {"hinge": [0.9, 0.08], "front_n": [-0.999, 0.046, 0.0]}
    face = C.front_of(door)
    h = C.fridge_frame(face)
    assert (h.x, h.y) == pytest.approx((0.9, 0.08), abs=1e-9)
    assert math.degrees(h.yaw) == pytest.approx(math.degrees(math.atan2(-0.046, 0.999)), abs=1e-6)
    # the door spans from the hinge toward -y (the right of the chair), as find_door's `shut`
    assert face.y < 0.08 and abs(face.y - 0.08) == pytest.approx(C.base_close.DOOR_WIDTH_M / 2, abs=0.01)


@pytest.mark.parametrize("holding", [False, True])
def test_at_the_goal_arm_mount_sees_the_fridge_as_the_target(holding):
    face = C.front_of(door_seen(Pose2D(0.3, -0.2, 0.4))).moved(C._pose(T_BASE_ARM)).moved(Pose2D(0.3, -0.2, 0.4))
    target = C.TARGETS[holding]
    goal = C.goal_for(face, target, T_BASE_ARM)
    seen = C.fridge_seen(face, goal, T_BASE_ARM)
    assert (seen.x, seen.y, seen.yaw_deg) == pytest.approx((target.x, target.y, target.yaw_deg), abs=1e-9)
    assert door_seen(goal)["hinge"] == pytest.approx([target.x, target.y], abs=1e-9)


@pytest.mark.parametrize("holding", [False, True])
def test_parked_at_the_goal(holding):
    chair = Chair(Pose2D(0.0, 0.0, 0.3), holding)
    chair.look()
    chair.pose = chair.guide.target.goal
    assert chair.wait().state == PARKED


def test_no_look_no_pose():
    chair = Chair(Pose2D(0.0, 0.0, 0.0))
    assert chair.guide.update(chair.pose).state == NO_POSE
    chair.guide.measured(None, chair.pose)
    assert chair.guide.update(chair.pose).state == NO_POSE


def test_far_from_the_goal_it_says_drive_and_odometry_alone_moves_the_box():
    chair = Chair(Pose2D(-1.0, -1.0, 0.0))
    assert chair.look().state in (FAR, NEAR)
    goal, looks = chair.guide.target.goal, []
    chair.guide.measured = lambda door, P: looks.append(door)  # no look while it drives
    chair.pose = Pose2D(goal.x - 0.3, goal.y, goal.yaw)
    p = chair.guide.update(chair.pose)
    assert p.state in (FAR, NEAR) and p.offset.ahead == pytest.approx(-0.3, abs=0.06)
    assert chair.guide.target.goal is goal


def test_off_by_more_than_the_tolerance_is_not_parked():
    chair = Chair(Pose2D(0.0, 0.0, 0.0))
    chair.look()
    g = chair.guide.target.goal
    for dx, dy, dyaw in ((0.08, 0, 0), (0, 0.08, 0), (0, 0, math.radians(8))):
        chair.pose = Pose2D(g.x, g.y, g.yaw) * Pose2D(dx, dy, dyaw)
        assert chair.wait().state != PARKED


def test_the_box_is_on_the_floor_in_front_of_the_scene_camera():
    chair = Chair(Pose2D(0.0, 0.0, 0.0))
    chair.look()
    chair.pose = chair.guide.target.goal * Pose2D(-1.6, 0.0, 0.0)  # 1.6 m short of it
    # the scene camera on the chair's right armrest, 1.0 m up, looking ahead and 35 deg down (optical: z ahead)
    look = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # columns: the camera's x, y, z in base_link
    down = np.array(
        [[math.cos(0.61), 0, math.sin(0.61)], [0, 1, 0], [-math.sin(0.61), 0, math.cos(0.61)]]
    )  # pitch down about base_link's y
    T_base_cam = np.eye(4)
    T_base_cam[:3, :3] = down @ look
    T_base_cam[:3, 3] = (0.25, -0.30, 1.0)
    T_W_cam = planar(chair.pose) @ T_base_cam
    K = np.array([[600.0, 0, 640], [0, 600.0, 360], [0, 0, 1]])
    zone = box_zone(chair.guide.target.box, np.linalg.inv(T_W_cam), K)
    assert zone.outline and all(0 <= u <= 1280 and 0 <= v <= 720 for u, v in zone.outline)
    front, back = max(v for _, v in zone.front), min(v for _, v in zone.outline if (_, v) not in zone.front)
    assert front < back  # the front edge (toward the fridge) further up the image: the box lies ahead on the floor


@pytest.mark.parametrize("name", ["PARKED", "FAR"])  # names: PARKED/FAR don't exist where the import above failed
def test_every_state_draws_and_parked_is_green(name):
    from ramms_ui_tools.render import render

    state = {"PARKED": PARKED, "FAR": FAR}[name]

    chair = Chair(Pose2D(0.0, 0.0, 0.0))
    chair.look()
    if state == PARKED:
        chair.pose = chair.guide.target.goal
    else:
        chair.pose = chair.guide.target.goal * Pose2D(-1.0, 0.0, 0.0)
    p = chair.wait()
    assert p.state == state
    zone = FloorZone(outline=((160, 250), (480, 250), (480, 380), (160, 380)), front=((160, 250), (480, 250)))
    ov = pickle.loads(
        pickle.dumps(floorbox_overlay(p, C._box.zone_for(zone, p), appliance="fridge", button=C.BUTTON_CLOSE))
    )
    img = render(np.full((400, 640, 3), 128, np.uint8), ov, bgr=False, aspect=1.0, height=720).astype(int)
    green = int(np.sum((img[..., 1] > img[..., 0] + 50) & (img[..., 1] > img[..., 2] + 30)))
    assert (green > 500) == (state == PARKED)


def test_the_words_ask_for_the_close_buttons():
    chair = Chair(Pose2D(0.0, 0.0, 0.0))
    chair.look()
    chair.pose = chair.guide.target.goal
    text, _ = C.words(chair.wait(), 1, 1)
    assert text == "Parked at the fridge. Press Close the door."
    assert isinstance(chair.guide.target.face, Face)


def test_once_fixed_it_never_looks_again_and_the_box_stays():
    chair = Chair(Pose2D(0.0, 0.0, 0.0))
    chair.look()
    target = chair.guide.target
    chair.pose = target.goal
    chair.wait(3.0)  # standing still: the open's guide would look again here
    assert not chair.guide.wants_looks()
    assert chair.guide.target is target


def test_the_nodes_tolerance_params_make_the_guides_tolerance_for_each_hand():
    """node._close_line_up builds the tolerance with tolerance_from: one per hand, from the fragment's lists."""
    cfg = {"close_line_up_tolerance_empty": [0.12, 0.15, 7], "close_line_up_tolerance_holding": [0.08, 0.1, 5.0]}
    for holding, want in ((False, (0.12, 0.15, 7.0)), (True, (0.08, 0.1, 5.0))):
        t = C.tolerance_from(cfg, holding)
        assert isinstance(t, Tolerance) and (t.along, t.across, t.yaw_deg) == want


def test_the_node_and_the_fragment_give_both_tolerances():
    """The defaults the node declares and the fragment's: a list of three for each hand (tolerance_from reads them)."""
    import pathlib
    import re

    pkg = pathlib.Path(C.__file__).resolve().parents[1]
    node = (pkg / "fridge_hook" / "node.py").read_text()
    fragment = (pkg / "rammp-alternative.yaml").read_text()
    for hand in ("empty", "holding"):
        key = f"close_line_up_tolerance_{hand}"
        for text, pattern in ((node, rf'"{key}": \[([^\]]*)\]'), (fragment, rf"{key}: \[([^\]]*)\]")):
            m = re.search(pattern, text)
            assert m, (key, pattern)
            C.tolerance_from({key: [float(v) for v in m.group(1).split(",")]}, hand == "holding")


def test_the_box_is_gen_1_5s_chair_round_base_link():
    """The chair's footprint is gen_1_5's (centred on its drive axle, base_link), not the toolkit's default, which
    reaches 1.1 m ahead: its box would be drawn half a metre toward the fridge."""
    xs = [p[0] for p in C.floor_box(Pose2D(0.0, 0.0, 0.0), Tolerance(0.0, 0.0, 0.0)).corners()]
    assert (min(xs), max(xs)) == pytest.approx((-0.59, 0.61), abs=1e-6)


def test_the_panel_says_why_it_waits_when_no_look_finds_the_door():
    unseen = C.Parking(NO_POSE, footprint=C.FOOTPRINT, label="fridge")
    assert C.words(unseen, C.UNSEEN_LOOKS - 1, 0)[1] != ("unseen",)  # not before UNSEEN_LOOKS looks
    assert C.words(unseen, C.UNSEEN_LOOKS, 0) == (C.UNSEEN, ("unseen",))
    assert C.words(unseen, C.UNSEEN_LOOKS + 5, 1)[1] != ("unseen",)  # one look found it: the tracker is fixing it
    placed = Chair(Pose2D(0.0, 0.0, 0.0)).look()
    assert placed.state != NO_POSE and C.words(placed, 10, 0)[1] != ("unseen",)  # placed: the box's own words


def test_the_frame_is_the_opens_floor_box_frame_before_and_after_the_fix():
    """run's frame: floor_box.overlay (#215) with no box before the fix and with the target's box after it."""
    chair = Chair(Pose2D(0.0, 0.0, 0.0))
    K = np.array([[600.0, 0, 640], [0, 600.0, 360], [0, 0, 1]])
    before = C._box.overlay(C.Parking(NO_POSE, footprint=C.FOOTPRINT, label="fridge"), None, None, None, K, "x")
    p = chair.look()
    after = C._box.overlay(p, chair.guide.target.box, None, np.eye(4), K, C.BUTTON_CLOSE)
    for ov in (before, after):
        pickle.loads(pickle.dumps(ov))


def test_a_stop_during_a_look_goes_through_and_a_bad_frame_is_a_look_that_found_nothing():
    from capability_engine import Cancelled

    logged = []

    class Cam:
        def __init__(self, error):
            self.error = error

        def grab(self):
            raise self.error

    with pytest.raises(Cancelled):
        C.grab_and_look(Cam(Cancelled()), logged.append)
    assert logged == []  # a Stop isn't a failed look
    assert C.grab_and_look(Cam(RuntimeError("no RGB-D frames")), logged.append) == (None, None)
    assert len(logged) == 1 and "look failed" in logged[0]


def test_one_look_never_places_the_box_two_that_agree_do():
    """A fix only (two looks that agree), not the open's first-look placement (#220): one scene look can take the
    fridge's inside wall for the door, and the box would jump when the fix came."""
    from fridge_hook.line_up import Tracker

    chair = Chair(Pose2D(0.0, 0.0, 0.0))
    wrong = door_seen(Pose2D(0.05, 0.0, math.radians(7.0)))  # a look 7 deg and 5 cm off
    chair.guide.measured(wrong, chair.pose)
    assert chair.guide.update(chair.pose).state == NO_POSE and chair.guide.target is None
    for _ in range(2):
        chair.guide.measured(door_seen(chair.pose), chair.pose)
    assert chair.guide.update(chair.pose).state != NO_POSE
    right = Chair(Pose2D(0.0, 0.0, 0.0))
    for _ in range(2):
        right.guide.measured(door_seen(right.pose), right.pose)
    got, want = chair.guide.tracker.face_W, right.guide.tracker.face_W
    assert (got.x, got.y, got.yaw) == pytest.approx((want.x, want.y, want.yaw), abs=1e-9)  # the wrong look left out
    assert Tracker(lambda: None).first_look_places  # the open's guide still places at its first look


def test_the_close_line_up_is_on_by_default():
    from pathlib import Path

    import yaml

    package = Path(C.__file__).resolve().parents[1]  # capabilities/fridge_hook
    assert '"ui_close_line_up": True,' in (package / "fridge_hook/node.py").read_text()
    assert yaml.safe_load((package / "rammp-alternative.yaml").read_text())["params"]["ui_close_line_up"] is True


# ---------------------------------------------------------------------------- parked where close_base planned


def _region_chair(holding, tolerance):
    chair = Chair(Pose2D(0.0, 0.0, 0.3), holding)
    chair.guide = C.Guide(
        C.TARGETS[holding],
        T_BASE_ARM,
        tolerance,
        odom=lambda: chair.pose,
        clock=lambda: chair.t,
        planned=C.Planned.load(holding),
    )
    chair.look()
    return chair


def _seen_offsets(step=0.01, reach=0.25, yaws=(-8.0, -4.0, 0.0, 4.0, 8.0)):
    r = np.arange(-reach, reach + 1e-9, step)
    return ((dx, dy, dw) for dw in yaws for dx in r for dy in r)


@pytest.mark.parametrize("holding", [False, True])
def test_the_bench_region_holds_each_target_and_ends_at_the_sweep(holding):
    planned = C.Planned.load(holding)
    t = C.TARGETS[holding]
    assert len(planned.planned) > 600 and 200 < planned.planned.sum() < len(planned.planned)
    assert planned.good((t.x, t.y, t.yaw_deg))
    assert not planned.good((t.x + 0.6, t.y, t.yaw_deg))  # past the sweep: nothing known there
    assert not planned.good((t.x, t.y, t.yaw_deg + 30.0))


@pytest.mark.parametrize("holding", [False, True])
def test_parked_off_the_box_where_close_base_planned_and_not_where_it_refused(holding):
    """12-10 robot: the guide wanted the chair exact. Parked is wherever the bench planned round the fridge as the
    chair sees it, not only inside the box the words steer to."""
    tol = Tolerance(along=0.05, across=0.05, yaw_deg=4.0)
    chair = _region_chair(holding, tol)
    target, face = chair.guide.target, chair.guide.target.face
    planned, t = chair.guide.planned, C.TARGETS[holding]
    from ramms_ui_tools.parking import offset

    off_box = refused = None
    for dx, dy, dw in _seen_offsets():
        seen = C.FridgeAt(t.x + dx, t.y + dy, t.yaw_deg + dw)
        pose = C.goal_for(face, seen, T_BASE_ARM)
        out_of_box = tol.ratio(offset(pose, target.goal, C.FOOTPRINT)) > 1.5
        good = planned.good((seen.x, seen.y, seen.yaw_deg))
        if out_of_box and good and off_box is None:
            off_box = pose
        if (
            not good
            and refused is None
            and np.any(
                planned.planned[np.all(np.abs(planned.seen - [seen.x, seen.y, seen.yaw_deg]) <= [0.03, 0.03, 2.0], 1)]
                == False  # noqa: E712 -- a refused bench position right there
            )
        ):
            refused = pose
    assert off_box is not None and refused is not None
    chair.pose = off_box
    p = chair.wait()
    assert p.state == PARKED and p.zone.inside
    text, _ = C.words(p, 1, 1)
    assert text == "Parked at the fridge. Press Close the door."
    chair.pose = refused
    assert chair.wait().state != PARKED


def test_once_in_the_region_a_little_past_its_edge_is_still_in():
    holding = False
    planned, t = C.Planned.load(holding), C.TARGETS[holding]
    region = C.PlannedRegion(planned, t, T_BASE_ARM, TOL)
    # out from the target along x until the bench stops planning: the first point out
    for dx in np.arange(0.0, 0.4, 0.005):
        q = C.FridgeAt(t.x + dx, t.y, t.yaw_deg)
        if not planned.good((q.x, q.y, q.yaw_deg)):
            break
    assert dx > 0.05
    region.inside = False
    assert not region.good(q)  # coming in: not yet
    region.inside = True
    assert region.good(q)  # already in: within REGION_STAY of a point that is
    far = C.FridgeAt(q.x + 0.05, q.y, q.yaw_deg)
    assert not region.good(far)


def test_the_guide_waits_for_odometry_from_a_new_tf_buffer():
    """12-10 robot: the press's new TF buffer had no odom -> base_link yet, and the guide refused at once."""
    now = [0.0]
    answers = iter([None, None, None, Pose2D(0.0, 0.0, 0.0)])
    checks = []
    C.wait_for_odom(
        lambda: next(answers),
        lambda: checks.append(1),
        clock=lambda: now[0],
        sleep=lambda s: now.__setitem__(0, now[0] + s),
    )
    assert len(checks) == 3 and now[0] < C.ODOM_WAIT_S
    now[0] = 0.0
    with pytest.raises(RuntimeError, match="no odometry"):
        C.wait_for_odom(
            lambda: None, lambda: None, clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)
        )
    assert now[0] >= C.ODOM_WAIT_S


def test_the_region_file_ships_with_the_package():
    import pathlib

    setup = (pathlib.Path(C.__file__).resolve().parents[1] / "setup.py").read_text()
    assert C.REGION_FILE.name in setup and C.REGION_FILE.exists()


def test_every_try_in_a_press_shares_one_scene_image_subscription():
    """Reviewer 12-10: each retry subscribed to the scene image again, and action subscriptions last the press."""
    from fridge_hook.scene_taps import IMAGE, INFO, SceneTaps

    made, got = [], []
    taps = SceneTaps(
        lambda kind, topic, cb: made.append((kind, topic, cb)), {IMAGE: "/scene/color", INFO: "/scene/info"}
    )
    for attempt in range(3):  # three tries' feeds
        feed = got.append
        taps.attach(IMAGE, feed)
        made[0][2](f"frame {attempt}")
        taps.detach(IMAGE, feed)
        made[0][2]("between tries")  # nobody attached: dropped
    taps.attach(INFO, got.append)
    assert [(k, t) for k, t, _ in made] == [(IMAGE, "/scene/color"), (INFO, "/scene/info")]
    assert got == ["frame 0", "frame 1", "frame 2"]
