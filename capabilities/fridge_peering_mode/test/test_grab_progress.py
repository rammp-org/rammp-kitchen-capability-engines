"""The grab's progress on the feed (grab_progress.py, reviewer round 3 (b)): Reach -> Grasp ->
Carry, the ETA from the trajectories as they are sent, the live reticle, the drive guide's cm
count and its "Resuming…", the hooks that feed them (RosIo, move_guard). No ROS."""

import pickle
import sys
import threading
import time
import types
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PIL")

import test_feed as tf  # noqa: E402 -- imports shelf_io with rammp_arm stubbed
import test_pan as tp  # noqa: E402
from fridge_peering_mode import annotate as an  # noqa: E402
from fridge_peering_mode import drive_guide as dg  # noqa: E402
from fridge_peering_mode import grab_progress as gp  # noqa: E402
from fridge_peering_mode import shelf_io  # noqa: E402
from fridge_peering_mode.shelf_view import CHOOSING, EXITING, GRABBING, Screen  # noqa: E402
from ramms_ui_tools import style  # noqa: E402
from ramms_ui_tools.progress import Checklist, WaitPill  # noqa: E402

CAN = tp.TOP[1]


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


def tracker():
    c = Clock()
    return gp.GrabTracker(typical_s={gp.REACH: 10.0, gp.GRASP: 8.0, gp.CARRY: 5.0}, clock=c), c


# ------------------------------------------------------------------ the steps and the ETA


def test_reach_counts_down_the_move_outs_own_seconds_then_a_moment():
    g, c = tracker()
    assert g.hud() is None and not g.active
    g.begin(CAN)
    assert g.hud().step == 0 and g.hud().eta_text == "Reach · ~10 s left"  # planning: typical
    c.t += 0.4
    g.move(4.0, "grab: the move out")  # the guard's check, as it is sent
    for dt, want in ((0.0, "Reach · 4 s left"), (1.5, "Reach · 3 s left"),
                     (2.4, "Reach · 1 s left"), (0.3, "Reach · a moment")):  # fmt: skip
        c.t += dt
        assert g.hud().eta_text == want


def test_grasp_takes_the_longer_of_its_trajectory_and_its_typical_rest():
    g, c = tracker()
    g.begin(CAN)
    g.step(gp.GRASP, CAN)
    assert g.current == gp.GRASP and g.hud().eta_text == "Grasp · ~8 s left"
    c.t += 1.0
    g.move(2.0)  # shorter than the step's typical rest: the rest, not exact
    assert g.eta() == (pytest.approx(7.0), False)
    c.t += 6.0
    g.move(3.0)  # longer than what is left of the typical: its own seconds, exact
    assert g.eta() == (pytest.approx(3.0), True) and g.hud().eta_text == "Grasp · 3 s left"
    c.t += 5.0
    assert g.hud().eta_text == "Grasp · a moment"  # overran: never a frozen "0 s"


def test_steps_only_go_forward_and_a_new_press_starts_again():
    g, c = tracker()
    g.begin(CAN)
    g.step(gp.GRASP)
    c.t += 2.0
    g.step(gp.GRASP)  # the grasp's next phase: the same step goes on
    assert g.hud().spin_s == pytest.approx(2.0)
    g.step(gp.CARRY)
    g.step(gp.GRASP)  # a late phase report: Carry stays
    assert g.current == gp.CARRY
    assert g.hud().eta_s is None  # the user is backing out: the guide's cm, no ETA
    g.move(3.2)
    assert g.hud().eta_text == "Carry · ~5 s left"  # the step's typical rest is the longer
    g.begin(CAN)  # Back out, then Grab again
    assert g.current == gp.REACH


def test_the_hold_pauses_the_eta_and_retry_starts_the_grasp_afresh():
    g, c = tracker()
    g.begin(CAN)
    g.step(gp.GRASP)
    c.t += 9.0
    g.hold()
    assert g.hud().paused and g.hud().eta_s is None
    assert not any(isinstance(x, WaitPill) for x in g.hud().layers())
    g.step(gp.GRASP)  # Retry
    assert g.hud().eta_text == "Grasp · ~8 s left"


def test_the_banner_lasts_until_the_arm_moves_or_times_out():
    g, c = tracker()
    g.begin(CAN)
    g.banner()
    assert g.hud().banner == gp.RESUMING
    g.step(gp.REACH)  # the move out's own hook: the same step, the banner stays
    assert g.hud().banner == gp.RESUMING
    g.move(3.0)
    assert g.hud().banner == ""
    g.banner()
    c.t += gp.BANNER_S + 0.1
    assert g.hud().banner == ""


def test_the_hud_layers_pickle_for_the_worker():
    g, c = tracker()
    g.begin(CAN)
    g.banner()
    layers = g.hud().layers()
    assert [type(x) for x in layers] == [Checklist, WaitPill, gp.StatusPill]
    assert layers[0].steps == gp.STEPS and layers[0].current == 0
    assert gp.WaitPill not in [type(x) for x in g.hud().layers(eta=False)]
    assert pickle.loads(pickle.dumps(an.Overlay(layers=layers))) is not None


# ------------------------------------------------------------------ the reticle


def closer(T, d):
    """The camera d m further along its own optical axis."""
    T = np.array(T, dtype=float)
    T[2, 3] -= d
    return T


def test_the_reticle_sits_on_the_item_and_grows_as_the_camera_closes_in():
    T0 = tp.OVERVIEW.T_cam_S
    rs = [gp.reticle(CAN, tp.FRONT, closer(T0, d), tp.K) for d in (0.0, 0.1, 0.2, 0.3)]
    radii = [r.radius for r in rs]
    assert all(b > a * 1.15 for a, b in zip(radii, radii[1:], strict=False)), radii
    for r, T in zip(rs, [closer(T0, d) for d in (0.0, 0.1, 0.2, 0.3)], strict=True):
        from fridge_peering_mode.items import project_box

        b = project_box(CAN, tp.FRONT, T, tp.K)
        assert b[0] <= r.center[0] <= b[2] and b[1] <= r.center[1] <= b[3]
    behind = closer(T0, 5.0)
    assert gp.reticle(CAN, tp.FRONT, behind, tp.K) is None


def test_the_reticle_is_drawn_yellow_on_its_centre():
    img = np.full((tp.H, tp.W, 3), 120, np.uint8)
    r = gp.reticle(CAN, tp.FRONT, tp.OVERVIEW.T_cam_S, tp.K)
    out = an.render(img, an.Overlay(layers=(r,)), bgr=False, aspect=1.0, height=720)
    layout = an.layout_for(img.shape, an.Overlay(), aspect=1.0, height=720)
    cx, cy = (int(round(v)) for v in layout.to_frame(r.center))
    assert tuple(out[cy, cx]) == style.ROLE_SELECTED  # the dot
    rr = int(r.radius * layout.scale[0])
    ring = out[cy, cx + rr - 3 : cx + rr + 4]
    assert any(tuple(p) == style.ROLE_SELECTED for p in ring)


# ------------------------------------------------------------------ on the feed


class _Img:
    def __init__(self, arr=None, t_ns=0):
        self.header = types.SimpleNamespace(
            frame_id="cam", stamp=types.SimpleNamespace(sec=t_ns // 10**9, nanosec=t_ns % 10**9)
        )
        if arr is not None:
            self.height, self.width = arr.shape[:2]
            self.encoding, self.step, self.data = "rgb8", arr.shape[1] * 3, arr.tobytes()


@pytest.fixture
def feed(monkeypatch):
    msg = types.SimpleNamespace(Image=_Img)
    monkeypatch.setitem(sys.modules, "sensor_msgs", types.SimpleNamespace(msg=msg))
    monkeypatch.setitem(sys.modules, "sensor_msgs.msg", msg)
    f = tf._feed(10 * tf.S, {})
    poses = {}
    f._T_at = lambda image: poses.get(shelf_io.stamp_ns(image))
    f._T_cam_S = lambda image: None  # no TF at all for a frame without a pose
    g, c = tracker()
    f.set_grab(g)
    return f, g, poses, tf.INFO


def test_a_grab_on_the_live_feed_draws_the_reticle_at_each_frames_own_pose(feed):
    f, g, poses, info = feed
    g.begin(CAN)
    screen = Screen(GRABBING, title="Can: moving to it")  # still None: the live camera
    arr = np.full((tp.H, tp.W, 3), 90, np.uint8)
    radii = []
    for k, d in enumerate((0.0, 0.15, 0.3)):
        img = _Img(arr, t_ns=k * 10**8)
        poses[shelf_io.stamp_ns(img)] = closer(tp.OVERVIEW.T_cam_S, d)
        layers = f.grab_layers(img, info)
        ret = [x for x in layers if isinstance(x, gp.Reticle)]
        assert len(ret) == 1 and any(isinstance(x, Checklist) for x in layers)
        radii.append(ret[0].radius)
        out = f.frame(img, info, screen)
        assert (out.width, out.height) == (720, 720)
    assert radii[0] < radii[1] < radii[2]
    g.step(gp.CARRY)  # in the fingers: no ring where it stood
    assert not any(isinstance(x, gp.Reticle) for x in f.grab_layers(img, info))
    g.end()
    assert f.grab_layers(_Img(arr), info) == ()


def test_the_feed_redraws_a_grab_every_tick_even_when_the_camera_pauses(feed):
    f, g, poses, info = feed
    arr = np.full((tp.H, tp.W, 3), 90, np.uint8)
    f._image, f._info, f._screen = _Img(arr), info, Screen(GRABBING)
    sent = []
    f._ctx = types.SimpleNamespace(publish_overlay_image=sent.append)
    f._hz = 50.0
    g.begin(CAN)
    th = threading.Thread(target=f._run, daemon=True)
    th.start()
    time.sleep(0.3)
    f._stop.set()
    th.join(1.0)
    assert len(sent) >= 5  # one camera frame, redrawn: the ETA and spinner keep moving


def test_a_chair_guide_replaces_the_eta_with_its_cm(feed):
    f, g, poses, info = feed
    g.begin(CAN)
    guide = dg.drive(1.2, 1.28)
    f.set_guide(guide)
    img = _Img(np.full((tp.H, tp.W, 3), 90, np.uint8))
    layers = f.grab_layers(img, info, guide=guide)
    assert not any(isinstance(x, WaitPill) for x in layers)
    assert any(isinstance(x, Checklist) for x in layers)


# ------------------------------------------------------------------ the drive guide's live count


def test_the_drive_cue_counts_cm_and_turns_green_with_hold_in_the_band():
    c = Clock()
    g = dg.Guides(clock=c)
    said = []
    for now in (1.28, 1.25, 1.22, 1.215):
        c.t += 0.1
        said.append(g.drive(1.2, now).cue_words)
    assert said == ["Forward 8 cm", "Forward 5 cm", "Hold!", "Hold!"]
    assert dg.drive(1.2, 1.12).cue_words == "Back 8 cm"
    assert dg.drive(1.2, 1.28).cue().arrow == "^" and not dg.drive(1.2, 1.28).cue().there
    img = np.full((400, 640, 3), 120, np.uint8)
    green = an.render(img, dg.drive(1.2, 1.21).apply(an.Overlay()), bgr=False, aspect=1.0,
                      height=720)  # fmt: skip
    slate = an.render(img, dg.drive(1.2, 1.28).apply(an.Overlay()), bgr=False, aspect=1.0,
                      height=720)  # fmt: skip
    n = lambda o: int(np.sum(np.all(o == np.array(style.SUCCESS), axis=-1)))  # noqa: E731
    assert n(green) > 5000 and n(slate) == 0


def test_the_cm_do_not_flicker_on_odometry_noise():
    g = dg.Guides()
    said = {g.drive(1.2, 1.2 + 0.05 + e).cm for e in (0.003, -0.003, 0.004, -0.002)}
    assert said == {5}
    assert g.drive(1.2, 1.2 + 0.04).cm == 4


def test_resuming_shows_the_moment_the_chair_stops_in_the_band():
    c = Clock()
    g = dg.Guides(clock=c)
    for now in (1.30, 1.25, 1.22, 1.21):  # driving in at 0.5 m/s
        c.t += 0.1
        assert g.drive(1.2, now).banner == ""
    for _ in range(4):  # stopped: a full 0.3 s later it says so
        c.t += 0.1
        got = g.drive(1.2, 1.209)
    assert got.there and got.stopped and got.banner == dg.RESUMING
    ov = got.apply(an.Overlay(message="Moving in front of the can"))
    assert any(isinstance(x, gp.StatusPill) for x in ov.layers)
    assert not any(type(x).__name__ == "MessagePill" for x in ov.layers)  # one pill at the top


def test_the_back_off_counts_down_to_clear_and_going_home():
    c = Clock()
    g = dg.Guides(clock=c)
    words = []
    for left in (0.08, 0.05, 0.02, 0.0):
        c.t += 0.1
        words.append(g.backoff(left).cue_words)
    assert words == ["Back 8 cm", "Back 5 cm", "Back 2 cm", "Clear!"]
    assert g.backoff(0.0).banner == dg.GOING_HOME


# ------------------------------------------------------------------ the hooks


def _io():
    class Feed(tf._Feed):
        def set_grab(self, g):
            self.grab = g

    io = tf._io(Feed(None))
    io._feed.set_grab(io.grab)
    return io


def test_rosio_follows_the_grab_through_its_screens_and_guides():
    io = _io()
    io._track(Screen(GRABBING, items=tuple(tp.TOP), selected="can_1"))
    assert io.grab.current == gp.REACH and io.grab.item is CAN
    moved = replace(CAN, center=(1.0, 0.0, 0.0))
    io.grab_step(gp.REACH, moved)  # base_follow's _run_in: the item as the arm sees it now
    assert io.grab.item is moved
    io.grab_move(4.0, "grab: the move out")
    assert io.grab.eta()[1] is True
    io.grab_step(gp.GRASP)
    io._track(Screen(shelf_io.HELD))
    assert io.grab.hud().paused
    io.show_backoff(0.2, panel=False)  # the close
    assert io.grab.current == gp.CARRY
    io.show_backoff(0.0, panel=False)
    io.clear_guide()  # out: "Going home…" stays until the carry moves
    assert io.grab.hud().banner == dg.GOING_HOME
    io._track(Screen(EXITING))  # carried home: the steps stay
    assert io.grab.active
    io._track(Screen(CHOOSING))
    assert not io.grab.active


def test_a_drive_guide_stopped_in_the_band_leaves_resuming_until_the_move_out():
    io = _io()
    c = Clock()
    io._guides = dg.Guides(clock=c)
    io._track(Screen(GRABBING, items=tuple(tp.TOP), selected="can_1"))
    for now in (1.4, 1.3, 1.21, 1.21, 1.21, 1.21, 1.21):
        c.t += 0.1
        io.show_drive(1.2, now, panel=False)
    io.clear_guide()  # the drive-in's auto-grab returned
    assert io.grab.hud().banner == gp.RESUMING
    io.grab_move(3.0, "grab: the move out")
    assert io.grab.hud().banner == ""


def test_an_exit_before_the_carry_ends_the_progress():
    io = _io()
    io._track(Screen(GRABBING, items=tuple(tp.TOP), selected="can_1"))
    io._track(Screen(EXITING))
    assert not io.grab.active


def test_the_move_guard_reports_each_trajectorys_seconds_not_streams():
    from fridge_peering_mode import move_guard as mg

    class Log:
        def info(self, m):
            pass

        warning = info

    ok = types.SimpleNamespace(ok=True, person_m=0.3, person_at="", points=2, why="")
    guard = mg.MoveGuard(Log(), measure=lambda q: ok)
    got = []
    guard.on_move = lambda s, label, kind: got.append((s, label, kind))
    q = np.zeros((2, 7))
    guard.check(q, "grab: the move out", "line", 4.2)
    guard.check(q, "the push", "stream")
    guard.check(q, "no seconds", "plan")
    assert got == [(4.2, "grab: the move out", "line")]
    guard.on_move = lambda *a: 1 / 0  # a broken listener never stops the move
    guard.check(q, "again", "line", 1.0)
