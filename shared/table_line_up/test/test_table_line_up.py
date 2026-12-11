"""The table line-up guide without ROS: where the goal puts the item, the table's edge from depth, which table and
item a look takes, the guide following the chair by odometry, and every frame drawing and pickling."""

import math
import pickle

import numpy as np
import pytest

ramms_ui_tools = pytest.importorskip("ramms_ui_tools")
from ramms_ui_tools.parking import PARKED, Face, Pose2D  # noqa: E402
from ramms_ui_tools.render import render  # noqa: E402

from table_line_up import guide as G  # noqa: E402

T_BASE_ARM = G.mat((0.077, 0.344, 0.502))  # gen_1_5
# the scene camera on gen_1_5: about 0.4 m ahead of base_link, 1.2 m up, looking forward and down 35 deg
_c, _s = math.cos(math.radians(35)), math.sin(math.radians(35))
T_BASE_CAM = np.eye(4)
T_BASE_CAM[:3, :3] = np.array([[0, -_s, _c], [-1, 0, 0], [0, -_c, -_s]])  # optical: z forward-down, x right, y down
T_BASE_CAM[:3, 3] = (0.40, 0.10, 1.20)
K = np.array([[300.0, 0, 320], [0, 300.0, 200], [0, 0, 1]])
TOP_Z = 0.75


def depth_of(points, shape=(400, 640)):
    T = np.linalg.inv(T_BASE_CAM)
    P = points @ T[:3, :3].T + T[:3, 3]
    P = P[P[:, 2] > 0.1]
    u = np.round(K[0, 0] * P[:, 0] / P[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * P[:, 1] / P[:, 2] + K[1, 2]).astype(int)
    ok = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    d = np.full(shape, np.inf)
    np.minimum.at(d, (v[ok], u[ok]), P[ok, 2])
    d[~np.isfinite(d)] = 0
    return d


def table_top(edge_x, yaw_deg=0.0):
    """A table's top (base_link points), its front edge at x = edge_x where y = 0, turned yaw_deg."""
    g = np.arange(0.0, 0.8, 0.005)
    w = np.arange(-0.9, 0.9, 0.005)
    xs, ys = np.meshgrid(g, w)
    a = math.radians(yaw_deg)
    x = edge_x + xs * math.cos(a) - ys * math.sin(a)
    y = xs * math.sin(a) + ys * math.cos(a)
    return np.c_[x.ravel(), y.ravel(), np.full(x.size, TOP_Z)]


def test_goal_puts_the_item_at_the_sweet_spot():
    face = Face(1.0, 0.0, math.pi, 1.6, 0.6, "table")  # the edge 1 m ahead, square, its normal toward the chair
    item = (1.3, -0.2)
    sweet = G.apply(T_BASE_ARM, [*G.GRAB.sweet, 0.0])[0][:2]
    goal = G.goal_for(face, item, sweet, heading_deg=0.0)
    seen = goal.inverse().points([item])[0]
    assert seen == pytest.approx(sweet, abs=1e-9)
    assert goal.yaw == pytest.approx(0.0, abs=1e-9)  # facing the table square
    turned = G.goal_for(face, item, sweet, heading_deg=-10.0)
    assert math.degrees(turned.yaw) == pytest.approx(-10.0)
    assert turned.inverse().points([item])[0] == pytest.approx(sweet, abs=1e-9)


@pytest.mark.parametrize("yaw_deg", [0.0, 8.0, -12.0])
def test_edge_from_depth_finds_the_front_edge_and_its_turn(yaw_deg):
    d = depth_of(table_top(1.10, yaw_deg))
    face = G.edge_from_depth(d, K, T_BASE_CAM, TOP_Z)
    assert face is not None
    # the normal points back toward the chair (about 180 deg), turned as the edge is
    off = math.degrees(math.atan2(math.sin(face.yaw - math.pi), math.cos(face.yaw - math.pi)))
    assert off == pytest.approx(yaw_deg, abs=1.5)
    x_at_y = 1.10 - math.tan(math.radians(yaw_deg)) * face.y  # the true edge's x at the fit's middle
    assert face.x == pytest.approx(x_at_y, abs=0.015)


def test_edge_from_depth_none_when_no_table_is_seen():
    assert G.edge_from_depth(np.zeros((400, 640)), K, T_BASE_CAM, TOP_Z) is None


def _box(cls, c, size, yaw=0.0):
    return dict(cls=cls, p=list(c), q=[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)], size=list(size))


def test_look_takes_the_table_the_container_is_on():
    objs = [
        _box("table", (1.4, 0.0, TOP_Z - 0.02), (0.8, 1.8, 0.04)),
        _box("table", (0.6, -1.5, 0.4), (0.6, 0.6, 0.04)),  # nearer, a low side table
        _box("food container", (1.3, -0.25, TOP_Z + 0.03), (0.17, 0.17, 0.06)),
    ]
    look = G.look_from(objs, np.eye(4), G.GRAB)
    assert look is not None and look.item == pytest.approx((1.3, -0.25, TOP_Z + 0.03))
    assert look.face.x == pytest.approx(1.0) and look.top_z == pytest.approx(TOP_Z)


def test_look_without_a_table_is_none():
    assert G.look_from([_box("food container", (1.3, 0, 0.8), (0.1, 0.1, 0.1))], np.eye(4), G.GRAB) is None


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_guide_follows_odometry_and_parks_at_the_goal():
    """The chair drives from short of the goal to it; the looks come from the start only (the guide is pinned in
    odom); at the goal it is lined up, and the overlay draws and pickles at every state."""
    clock, odom = Clock(), {"P": Pose2D(0.0, 0.0, 0.0)}
    g = G.Guide(G.GRAB, T_BASE_ARM, T_BASE_CAM, K, (640, 400), lambda: odom["P"], clock=clock)
    face = Face(1.4, 0.0, math.pi, 1.6, 0.6, "table")
    item = (1.75, -0.05)
    for _ in range(G.LOCK_N):
        g.measured(G.Look(face, TOP_Z, (*item, TOP_Z + 0.03)), odom["P"])
    v = g.view()
    assert v.parking.state != PARKED and v.target_px and v.live_px
    goal = g.goal_W
    seen = goal.inverse().points([item])[0]
    assert seen == pytest.approx(g.sweet_base, abs=1e-6)
    frames = []
    for k in range(40):  # drive straight to the goal, then hold still
        u = min(1.0, k / 25)
        odom["P"] = Pose2D(goal.x * u, goal.y * u, goal.yaw * u)
        clock.t += 0.1
        v = g.view()
        frames.append(render(np.zeros((400, 640, 3), np.uint8), G.overlay(v, G.GRAB), bgr=True))
        pickle.dumps(G.overlay(v, G.GRAB))
    assert v.parking.state == PARKED
    assert G.sentence(v.parking, G.GRAB)[0].startswith("Lined up")
    assert all(f.shape[0] > 0 for f in frames)


def test_guide_no_pose_before_any_look():
    g = G.Guide(G.PLACE, T_BASE_ARM, T_BASE_CAM, K, (640, 400), lambda: None, clock=Clock())
    v = g.view()
    assert v.parking.state == "no_pose" or v.target_px == ()
    assert G.overlay(v, G.PLACE).message == "Looking for the table"


def _guide_at(odom):
    clock = Clock()
    g = G.Guide(G.GRAB, T_BASE_ARM, T_BASE_CAM, K, (640, 400), lambda: odom["P"], clock=clock)
    return g, clock


def test_with_odom_the_table_is_fixed_after_the_first_looks_and_later_drift_moves_nothing():
    odom = {"P": Pose2D(0.0, 0.0, 0.0)}
    g, clock = _guide_at(odom)
    face, item = Face(1.4, 0.0, math.pi, 1.6, 0.6, "table"), (1.75, -0.05, TOP_Z + 0.03)
    for _ in range(G.LOCK_N - 1):
        g.measured(G.Look(face, TOP_Z, item), odom["P"])
    assert g.view().parking.state == "no_pose"  # nothing drawn before the fix
    g.measured(G.Look(face, TOP_Z, item), odom["P"])
    assert not g.wants_looks
    goal = g.view() and g.goal_W
    g.measured(G.Look(Face(1.43, 0.0, math.pi, 1.6, 0.6, "table"), TOP_Z, (1.78, -0.05, TOP_Z)), odom["P"])
    g.view()
    assert (g.goal_W.x, g.goal_W.y, g.goal_W.yaw) == (goal.x, goal.y, goal.yaw)  # the drifted look moved nothing


def test_once_the_chair_is_still_the_table_is_taken_again():
    odom = {"P": Pose2D(0.0, 0.0, 0.0)}
    g, clock = _guide_at(odom)
    face, item = Face(1.4, 0.0, math.pi, 1.6, 0.6, "table"), (1.75, -0.05, TOP_Z + 0.03)
    for _ in range(G.LOCK_N):
        g.measured(G.Look(face, TOP_Z, item), odom["P"])
    odom["P"] = Pose2D(0.10, 0.0, 0.0)  # drove 10 cm; odometry says 10, the camera will see 13 (slip)
    g.watch(odom["P"], clock.t)
    assert not g.wants_looks  # just stopped
    clock.t += G.STILL_S
    g.watch(odom["P"], clock.t)
    assert g.wants_looks  # still long enough: look again
    seen = Face(1.4 - 0.13, 0.0, math.pi, 1.6, 0.6, "table")  # the table as the camera sees it from here
    for _ in range(G.LOCK_N):
        g.measured(G.Look(seen, TOP_Z, (1.75 - 0.13, -0.05, TOP_Z)), odom["P"])
    assert not g.wants_looks
    (x, _, _), it = g.fixed
    assert x == pytest.approx(1.4 - 0.03) and it[0] == pytest.approx(1.75 - 0.03)  # the 3 cm, now in the fix


# -- the floor-box view (floor_box.py, ui_line_up_style floor_box)


def _parked_guide():
    """A guide that has measured the table and the container, and the chair driven to its goal and held there."""
    clock, odom = Clock(), {"P": Pose2D(0.0, 0.0, 0.0)}
    g = G.Guide(G.GRAB, T_BASE_ARM, T_BASE_CAM, K, (640, 400), lambda: odom["P"], clock=clock)
    face, item = Face(1.4, 0.0, math.pi, 1.6, 0.6, "table"), (1.75, -0.05)
    for _ in range(G.LOCK_N):
        g.measured(G.Look(face, TOP_Z, (*item, TOP_Z + 0.03)), odom["P"])
    g.view()
    goal = g.goal_W
    for k in range(40):
        u = min(1.0, k / 25)
        odom["P"] = Pose2D(goal.x * u, goal.y * u, goal.yaw * u)
        clock.t += 0.1
        v = g.view()
    return g, v, odom["P"]


def test_the_floor_box_is_the_chair_at_the_guides_goal():
    from table_line_up import floor_box as FB

    g, v, P = _parked_guide()
    box = FB.Boxes(g.tolerance, G.FOOTPRINT).box(g.goal_W)
    assert (box.goal.x, box.goal.y, box.goal.yaw) == pytest.approx((g.goal_W.x, g.goal_W.y, g.goal_W.yaw))
    assert box.contains(g.goal_W, G.FOOTPRINT)  # parked at the goal: inside the box
    assert not box.contains(Pose2D(g.goal_W.x - 0.5, g.goal_W.y, g.goal_W.yaw), G.FOOTPRINT)  # half a metre short


def test_the_box_is_built_once_per_goal():
    from table_line_up import floor_box as FB

    g, _, _ = _parked_guide()
    boxes = FB.Boxes(g.tolerance, G.FOOTPRINT)
    assert boxes.box(g.goal_W) is boxes.box(g.goal_W)
    assert boxes.box(None) is None


def test_the_floor_box_frame_draws_and_pickles_and_says_grab_when_parked():
    from table_line_up import floor_box as FB

    g, v, P = _parked_guide()
    assert v.parking.state == PARKED
    box = FB.Boxes(g.tolerance, G.FOOTPRINT).box(g.goal_W)
    T_odom_cam = G.pose3(P) @ T_BASE_CAM
    ov = FB.overlay(v.parking, box, P, np.linalg.inv(T_odom_cam), K, G.GRAB.button)
    pickle.dumps(ov)  # drawn in the feed's worker process
    frame = render(np.zeros((400, 640, 3), np.uint8), ov, bgr=True, aspect=1.0, height=720)
    assert frame.shape == (720, 720, 3)
    assert FB.sentence(v.parking, G.GRAB.button, G.GRAB.anyway)[0] == "Parked at the table. Press Grab."


def test_before_any_look_the_floor_box_view_looks_for_the_table():
    from table_line_up import floor_box as FB

    g = G.Guide(G.GRAB, T_BASE_ARM, T_BASE_CAM, K, (640, 400), lambda: None, clock=Clock())
    v = g.view()
    ov = FB.overlay(v.parking, None, None, None, K, G.GRAB.button)
    pickle.dumps(ov)
    assert FB.sentence(v.parking, G.GRAB.button, G.GRAB.anyway)[0].startswith("Looking for the table")


def test_the_runner_knows_both_styles():
    from table_line_up import run

    assert run.STYLES == ("floor_box", "ghost_top")


# -- the runner (run.run) with fakes: its own scope, a beat that takes no pause, the place's spot needs odom


def _engine_error(monkeypatch):
    """capability_engine's EngineError, or a stand-in where its messages aren't built (the error's code and
    recoverable are all these tests read)."""
    import sys
    import types

    try:
        from capability_engine import EngineError

        return EngineError
    except ImportError:

        class EngineError(Exception):
            def __init__(self, error_code, message, recoverable=False):
                super().__init__(message)
                self.error_code, self.recoverable = error_code, recoverable

        monkeypatch.setitem(sys.modules, "capability_engine", types.SimpleNamespace(EngineError=EngineError))
        return EngineError


def _run_with_fakes(monkeypatch, *, spot_arm=None, odom_at_press=True, beat=False):
    pytest.importorskip("rclpy")
    _engine_error(monkeypatch)
    from types import SimpleNamespace

    from ramms_ui_tools import ros as uiros

    from table_line_up import run as R

    subs = []

    class Buffer:
        def lookup_transform(self, target, source, _t):
            if (target, source) == ("odom", "base_link") and not state["odom"]:
                raise LookupError("no odom")
            q = SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
            return SimpleNamespace(
                transform=SimpleNamespace(translation=SimpleNamespace(x=0.0, y=0.0, z=0.0), rotation=q)
            )

    class Scope:
        def create_subscription(self, msg_type, topic, cb, qos):
            subs.append(topic)
            if topic == "/scene/info":
                cb(SimpleNamespace(k=K.ravel().tolist(), width=640, height=400))
            if topic == "/scene/depth":
                cb(
                    SimpleNamespace(
                        header=SimpleNamespace(frame_id="cam", stamp=SimpleNamespace(sec=0, nanosec=0)),
                        encoding="32FC1",
                        data=np.zeros(4, np.float32).tobytes(),
                        height=2,
                        width=2,
                    )
                )

        def create_tf_buffer(self):
            return Buffer()

    class Engine:
        def create_action_subscription(self, *a, **k):
            raise AssertionError("subscribed for the whole action")

        def create_action_tf_buffer(self):
            raise AssertionError("a tf buffer for the whole action")

        def get_logger(self):
            return SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)

    state = {"odom": True, "waits": 0}
    progress = []

    def wait(wanted, timeout):
        state["waits"] += 1
        if state["waits"] < 3:
            return None
        state["odom"] = odom_at_press
        return "go"

    feed = SimpleNamespace(
        source=None, set_overlay=lambda f: None, start=lambda: None, stop=lambda: None, set_source=lambda m: None
    )
    monkeypatch.setattr(uiros, "overlay_feed", lambda ctx, **k: feed)
    if beat:
        monkeypatch.setattr(R, "BEAT_S", 0.0)
    ui = SimpleNamespace(show_overlay=lambda: True, send=lambda *a, **k: True, _wait=wait)
    ctx = SimpleNamespace(progress=lambda *a, **k: progress.append(k.get("pausable", True)), checkpoint=lambda: None)
    out = R.run(
        Engine(),
        ctx,
        ui,
        G.PLACE if spot_arm else G.GRAB,
        ("/scene/color", "/scene/depth", "/scene/info"),
        lambda *a: None,
        spot_arm=spot_arm,
        timeout_s=30.0,
        scope=Scope(),
    )
    return out, subs, progress


def test_the_runner_subscribes_on_its_own_scope(monkeypatch):
    _, subs, _ = _run_with_fakes(monkeypatch)
    assert sorted(subs) == sorted(["/perception/object_detections", "/scene/depth", "/scene/info", "/scene/color"])


def test_the_beat_is_not_pausable(monkeypatch):
    _, _, progress = _run_with_fakes(monkeypatch, beat=True)
    assert progress and not any(progress)


def test_place_pressed_without_odom_is_refused_not_placed_at_the_old_spot(monkeypatch):
    EngineError = _engine_error(monkeypatch)
    with pytest.raises(EngineError) as e:
        _run_with_fakes(monkeypatch, spot_arm=(0.75, -0.13, 0.75), odom_at_press=False)
    assert e.value.error_code == "line_up_no_tf" and e.value.recoverable


def test_the_grab_target_is_where_todays_grab_worked():
    # 12-11 01:12 UTC: grabbed with the container 0.79 m ahead, 0.32 m right; refused at 0.845 m ("too far")
    assert G.GRAB.sweet == (0.79, -0.32)


def test_a_task_with_another_item_place_puts_the_item_there():
    """The engines' line_up_item_xy: the task with its sweet replaced moves the goal so the item sits there."""
    import dataclasses

    task = dataclasses.replace(G.GRAB, sweet=(0.70, -0.25))
    odom = {"P": Pose2D(0.0, 0.0, 0.0)}
    g = G.Guide(task, T_BASE_ARM, T_BASE_CAM, K, (640, 400), lambda: odom["P"], clock=Clock())
    face, item = Face(1.4, 0.0, math.pi, 1.6, 0.6, "table"), (1.75, -0.05)
    for _ in range(G.LOCK_N):
        g.measured(G.Look(face, TOP_Z, (*item, TOP_Z + 0.03)), odom["P"])
    g.view()
    seen = g.goal_W.inverse().points([item])[0]  # the item from the chair at its goal, in base_link
    want = G.apply(T_BASE_ARM, [0.70, -0.25, 0.0])[0][:2]
    assert seen == pytest.approx(want, abs=1e-6)
