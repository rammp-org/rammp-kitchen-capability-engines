"""Perceived speed on the grab's feed (reviewer-10; P5(b) of reviewer-11): the feed live from the
action's start, per-route typical step lengths, sub-phase labels with the scan line while the
camera is read, "Plotting path…" on an uncached Grab, the candidate paths projected on the live
wrist feed (trying, refused, taken), the carry's chips, and "drive +N cm" badges before Grab. The
hooks are read-only: what is planned and sent is the same with them as without. No ROS."""

import pickle
import sys
import types

import numpy as np
import pytest

pytest.importorskip("PIL")

import test_feed as tf  # noqa: E402 -- imports shelf_io with rammp_arm stubbed
import test_pan as tp  # noqa: E402
from fridge_peering_mode import annotate as an  # noqa: E402
from fridge_peering_mode import grab_progress as gp  # noqa: E402
from fridge_peering_mode import shelf_grab as sg  # noqa: E402
from fridge_peering_mode import shelf_io  # noqa: E402
from fridge_peering_mode.shelf_view import GRABBING, SCANNING, Screen  # noqa: E402
from ramms_ui_tools import style  # noqa: E402
from ramms_ui_tools.progress import WaitPill  # noqa: E402

CAN = tp.TOP[1]
T0 = np.asarray(tp.OVERVIEW.T_cam_S, dtype=float)


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


def tracker(route=None):
    c = Clock()
    g = gp.GrabTracker(clock=c)
    g.begin(CAN, route)
    return g, c


def cam_pos():
    """The overview camera's centre in arm_mount."""
    return -T0[:3, :3].T @ T0[:3, 3]


def corridor(n=12):
    """A tool path from just under the camera to the can (arm_mount): the forward half of a move
    out as the wrist camera at the look-at sees it."""
    a = cam_pos() + np.array([0.0, 0.0, -0.05])
    b = np.asarray(CAN.center, dtype=float) + np.array([-0.12, 0.0, 0.03])
    s = np.linspace(0.0, 1.0, n)[:, None]
    bow = np.sin(np.pi * s) * np.array([0.0, 0.05, 0.04])
    return a + s * (b - a) + bow


def pill(g):
    return next(x for x in g.hud().layers() if isinstance(x, WaitPill)).text


# ------------------------------------------------------------------ §1.2 per-route typical lengths


def test_each_route_has_its_typical_step_lengths_from_the_merged_timings():
    assert set(gp.TYPICAL_BY_ROUTE) == {sg.CAN, sg.CUP, sg.TAKE_OUT}
    g, c = tracker(sg.CAN)
    g.step(gp.GRASP, CAN)
    assert g.hud().eta_text == "Grasp · ~7 s left"  # 6.6 s: no longer #142's "~18 s"
    g, c = tracker(sg.CUP)
    g.step(gp.GRASP, CAN)
    assert g.hud().eta_text == "Grasp · ~24 s left"
    g, c = tracker(sg.TAKE_OUT)
    assert g.hud().eta_text == "Reach · ~12 s left"
    g, c = tracker(None)  # no known grab: the routes' medians
    assert g.typical == gp.TYPICAL_S


def test_typical_lengths_given_to_the_tracker_win_over_the_routes():
    g = gp.GrabTracker(typical_s={gp.REACH: 3.0, gp.GRASP: 4.0, gp.CARRY: 5.0}, clock=Clock())
    g.begin(CAN, sg.CUP)
    assert g.hud().eta_text == "Reach · ~3 s left"


def test_rosio_starts_the_grab_with_the_items_route():
    io = tf._io(tf._Feed(None))
    io._track(Screen(GRABBING, items=tuple(tp.TOP), selected=CAN.item_id))
    assert io.grab.typical == gp.TYPICAL_BY_ROUTE[sg.route_of(CAN)]


# ------------------------------------------------------------------ §1.3 / §1.4 the sub-phases


def test_a_sub_phase_names_what_the_robot_does_with_the_steps_eta():
    g, c = tracker(sg.CUP)
    g.step(gp.GRASP, CAN)
    g.doing("Finding blue handle…", sweep=True)
    hud = g.hud()
    assert hud.sweep and pill(g) == "Finding blue handle… · ~24 s"
    c.t += 3.0
    assert pill(g) == "Finding blue handle… · ~21 s"
    g.move(1.1, "grab: to the measured pre")  # the arm moves: the trajectory's ETA again
    assert g.hud().label == "" and not g.hud().sweep
    g.doing("Planning handle grasp…")
    g.hold()  # refused at the pre-look: no label, no ETA
    assert g.hud().label == "" and not any(isinstance(x, WaitPill) for x in g.hud().layers())


def test_a_sub_phase_shows_even_under_a_chair_guide_and_never_without_a_grab():
    g, c = tracker(sg.CAN)
    g.doing(gp.PLOTTING)
    layers = g.hud().layers(eta=False)  # a guide's count stands in for the ETA, not the label
    assert [x.text for x in layers if isinstance(x, WaitPill)] == [gp.PLOTTING]
    g.step(gp.GRASP)  # a new step: the label was the last step's
    assert g.hud().label == ""
    g.end()
    g.doing("Re-checking item…", True)
    assert g.hud() is None


@pytest.mark.parametrize(
    "phase, message, want",
    [
        ("detect", "Food container: finding its brim", ("Finding rim…", True)),
        ("plan", "planning the way into the cup's handle", ("Planning handle grasp…", False)),
        ("plan", "Food container: the take-out", ("Planning take-out…", False)),
        ("plan", "Food container: planning the grasp on its brim", ("Planning rim grasp…", False)),
        ("approach", "into the cup's handle", ("", False)),
        ("raise", "lifting the cup", ("", False)),
        ("held", "anything", None),
    ],
)
def test_strategy_phases_become_pill_labels(phase, message, want):
    assert gp.phase_label(phase, message) == want


def test_every_label_fits_the_pill_at_the_minimum_text_size():
    """STYLE_GUIDE.md: never below 28 px; the pill's own fit shrinks long words, so check none
    of ours needs it (the widest ETA suffix included)."""
    from ramms_ui_tools.canvas import Canvas

    c = Canvas(np.zeros((720, 720, 3), np.uint8), False)
    lay = an.layout_for((480, 640, 3), an.Overlay(), aspect=1.0, height=720)
    ax0, _, ax1, _ = lay.area
    px = c.px(28)
    room = (ax1 - ax0) - 2 * c.px(24) - 2 * c.px(16) - int(px * 0.8) - c.px(10)
    phases = (("detect", "brim"), ("plan", "handle"), ("plan", "take-out"), ("plan", "brim"))
    words = [gp.PLOTTING, gp.RECHECKING, *gp.LOOK_LABELS.values(), "Checking arm shape 12/12…",
             "Near forearm · trying 4/4", "Out of reach · trying 12/12",
             *(gp.phase_label(*p)[0] for p in phases)]  # fmt: skip
    for w in words:
        text = f"{w} · ~24 s"
        assert c.fit_px(text, px, room) == px, text


# ------------------------------------------------------------------ §2 the candidate paths


@pytest.mark.parametrize(
    "why, words",
    [
        ("the move out: arm_forearm_link 2.0 cm from person/lap (needs 10 cm)", "Near lap"),
        ("arm_bracelet_link 3.1 cm from the user's forearm (needs 4.5 cm: ...)", "Near forearm"),
        ("arm_wrist 0.4 cm from seat/back (padded, needs 1 cm)", "Near seat"),
        ("the pre-look pose is 12 cm past the guided route's reach", "Out of reach"),
        ("the guided route: no local IK 40% of the way (limits)", "Out of reach"),
        ("the guided route: J6 jumps 31 deg 72% of the way", "Joint flip"),
        ("cuRobo: IK_FAIL", "No plan"),
        ("something new", "Blocked"),
    ],
)
def test_a_refusal_reads_as_two_or_three_words(why, words):
    assert gp.short_reason(why) == words


def test_trying_refused_taken_then_a_rail_with_chips():
    g, c = tracker(sg.CUP)
    pts = corridor(40)
    g.preview(pts, gp.TRYING, "path", 0, 4, item_id=CAN.item_id)
    hud = g.hud()
    assert hud.label == "Checking path 1/4…" and hud.path[1] == gp.TRYING
    assert len(hud.path[0]) <= gp.PREVIEW_PTS  # downsampled: a few points through the lock
    assert hud.chips == (4, 0, (), None)
    c.t += 0.5
    g.preview(pts, gp.REJECTED, "path", 0, 4, "arm 2 cm from person/lap", CAN.item_id)
    g.preview(pts, gp.TRYING, "path", 1, 4, item_id=CAN.item_id)
    hud = g.hud()
    assert hud.label == "Near lap · trying 2/4"  # the reason read before the next try
    assert hud.ghost is not None and hud.path[1] == gp.TRYING and hud.chips == (4, 1, (0,), None)
    c.t += gp.REJECT_LABEL_S + 0.01
    assert g.hud().label == "Checking path 2/4…" and g.hud().ghost is None
    g.preview(pts, gp.ACCEPTED, "path", 1, 4, item_id=CAN.item_id)
    hud = g.hud()
    assert hud.clear and hud.label == "" and hud.chips == (4, 1, (0,), 1)
    assert any(isinstance(x, gp.StatusPill) and x.text == gp.PATH_CLEAR for x in hud.layers())
    g.move(7.7, "grab: the move out")  # sent: the chips go, the rail stays
    c.t += gp.ACCEPT_S + gp.RAIL_EASE_S + 0.01
    hud = g.hud()
    assert hud.path[1] == gp.RAIL and not hud.clear and hud.chips is None
    g.step(gp.GRASP)  # at the pre-look: the move out's rail is done
    assert g.hud().path is None


def test_another_items_candidates_and_no_grab_are_ignored():
    g, c = tracker(sg.CAN)
    g.preview(corridor(), gp.TRYING, "path", 0, 4, item_id="cup_9")  # the cache, another item
    assert g.hud().path is None and g.hud().label == ""
    g.end()
    g.preview(corridor(), gp.TRYING, "path", 0, 4, item_id=CAN.item_id)
    assert g.hud() is None


def test_a_search_behind_the_camera_shows_chips_only():
    g, c = tracker(sg.CAN)
    g.step(gp.CARRY)
    for k, state in ((0, gp.TRYING), (0, gp.REJECTED), (1, gp.TRYING)):
        g.preview(None, state, "carry", k, 10, "J4 at its limit")
    hud = g.hud()
    assert hud.path is None and hud.chips == (10, 1, (0,), None)
    assert any(isinstance(x, gp.Chips) for x in hud.layers(eta=False))
    g.preview(None, gp.ACCEPTED, "carry", 1, 10)
    assert not g.hud().clear  # no "Path clear" over the back-off guide
    c.t += gp.ACCEPT_S + 0.01
    assert g.hud().chips is None


def test_a_path_is_clipped_at_the_cameras_near_plane():
    pts = corridor()
    runs = gp.project_path(pts, T0, tp.K)
    assert len(runs) == 1
    first = np.asarray(runs[0][0])
    C = (T0[:3, :3] @ pts.T).T + T0[:3, 3]
    assert C[0, 2] < gp.NEAR_M < C[-1, 2]  # it starts behind the near plane
    assert len(runs[0]) <= len(pts)  # cut where it crosses, not before
    u, v = gp.project_path(pts[-2:], T0, tp.K)[0][-1]
    p = C[-1]
    assert (u, v) == pytest.approx((tp.K[0, 0] * p[0] / p[2] + tp.K[0, 2],
                                    tp.K[1, 1] * p[1] / p[2] + tp.K[1, 2]))  # fmt: skip
    assert np.all(np.isfinite(first))
    behind = np.array([cam_pos() - 0.2 * T0[2, :3], cam_pos() - 0.3 * T0[2, :3]])
    assert gp.project_path(behind, T0, tp.K) == ()


def test_the_path_layers_draw_and_pickle_for_the_worker():
    img = np.full((tp.H, tp.W, 3), 120, np.uint8)
    runs = gp.project_path(corridor(), T0, tp.K)
    n_blue = {}
    for state, age in ((gp.TRYING, 0.3), (gp.REJECTED, 0.0), (gp.ACCEPTED, 0.1), (gp.RAIL, 2.0)):
        layer = gp.PathPreview(runs, state, age)
        ov = an.Overlay(layers=(layer, gp.Chips(4, 1, (0,), None)))
        assert pickle.loads(pickle.dumps(ov)) == ov
        out = an.render(img, ov, bgr=False, aspect=1.0, height=720)
        n_blue[state] = int(np.sum(np.all(out == np.array(style.ROLE_PROGRESS), axis=-1)))
    assert n_blue[gp.ACCEPTED] > n_blue[gp.TRYING] > 300  # solid beats dashed
    assert n_blue[gp.RAIL] < 300  # translucent: blended with the image, not the token itself
    assert gp.PathPreview(runs, gp.REJECTED, gp.REJECT_S + 0.01).alpha() == 0.0
    yellow = an.render(img, an.Overlay(layers=(gp.PathPreview(runs),)), bgr=False, aspect=1.0,
                       height=720)  # fmt: skip
    assert not np.any(np.all(yellow == np.array(style.ROLE_SELECTED), axis=-1))  # never yellow


# ------------------------------------------------------------------ on the feed


@pytest.fixture
def feed(monkeypatch):
    import test_grab_progress as tgp

    msg = types.SimpleNamespace(Image=tgp._Img)
    monkeypatch.setitem(sys.modules, "sensor_msgs", types.SimpleNamespace(msg=msg))
    monkeypatch.setitem(sys.modules, "sensor_msgs.msg", msg)
    f = tf._feed(10 * tf.S, {})
    f._T_at = lambda image: T0
    f._T_cam_S = lambda image: T0
    return f, tgp._Img


def _pixels(msg):
    return np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.width, 3)


def gold(arr):
    """Pixels the scan line's gold light warmed (the grey image has none)."""
    a = arr.astype(int)
    return int(np.sum((a[..., 0] > 150) & (a[..., 2] < a[..., 0] - 40)))


def test_before_the_front_is_measured_the_feed_is_live_with_the_scan_line(feed):
    f, Img = feed
    f.set_front(None)
    f.say(shelf_io.HOMING)
    assert f._screen.phase == SCANNING and f._screen.message == shelf_io.HOMING
    assert shelf_io.animated(f._screen)  # redrawn every tick: the line sweeps
    arr = np.full((tp.H, tp.W, 3), 90, np.uint8)
    out = _pixels(f.frame(Img(arr), tf.INFO, f._screen))
    assert out.shape == (720, 720, 3) and gold(out) > 100
    f.say(shelf_io.MEASURING)
    f.set_front(tp.FRONT)  # the session's
    assert f._front is tp.FRONT


def test_the_camera_being_read_sweeps_the_scan_line_over_a_grab(feed):
    f, Img = feed
    g, c = tracker(sg.CUP)
    f.set_grab(g)
    arr = np.full((tp.H, tp.W, 3), 90, np.uint8)
    screen = Screen(GRABBING, title="Cup: reaching in")
    quiet = _pixels(f.frame(Img(arr), tf.INFO, screen))
    g.doing("Finding blue handle…", sweep=True)
    looking = _pixels(f.frame(Img(arr), tf.INFO, screen))
    assert gold(looking) > gold(quiet) + 100


def test_the_feed_projects_the_candidate_with_each_frames_pose(feed):
    f, Img = feed
    g, c = tracker(sg.CAN)
    f.set_grab(g)
    g.preview(corridor(), gp.TRYING, "path", 0, 4, item_id=CAN.item_id)
    img = Img(np.full((tp.H, tp.W, 3), 90, np.uint8))
    layers = f.grab_layers(img, tf.INFO)
    paths = [x for x in layers if isinstance(x, gp.PathPreview)]
    assert len(paths) == 1 and paths[0].state == gp.TRYING
    assert paths[0].runs == gp.project_path(corridor(), T0, tp.K)  # this frame's pose
    g.preview(corridor(), gp.REJECTED, "path", 0, 4, "J6 jumps", CAN.item_id)
    states = [x.state for x in f.grab_layers(img, tf.INFO) if isinstance(x, gp.PathPreview)]
    assert states == [gp.REJECTED]  # the ghost alone, fading
    out = f.frame(img, tf.INFO, Screen(GRABBING))
    assert (out.width, out.height) == (720, 720)


def test_out_of_reach_items_carry_their_drive_badge_before_grab(feed):
    f, Img = feed
    io = tf._io(f)
    screen = Screen(tf.CHOOSING, items=tuple(tp.TOP), selected=tp.TOP[0].item_id)
    io.route_badge(CAN.item_id, gp.drive_badge(0.118))
    ov = f.overlay(None, tf.INFO, screen, T0, tp.K)
    labels = {b.label for b in ov.boxes}
    assert "can · drive +12 cm" in labels
    io.route_badge(CAN.item_id, "")  # planned again in reach
    assert "can · drive +12 cm" not in {b.label for b in f.overlay(None, tf.INFO, screen, T0,
                                                                     tp.K).boxes}  # fmt: skip
    io.route_badge(CAN.item_id, "drive +5 cm")
    io.route_badge(None)  # a new scan: none until its routes say
    assert f._badges == {}
    numbered = Screen(tf.CHOOSING, items=tuple(tp.TOP), labels=((CAN.item_id, "1"),))
    io.route_badge(CAN.item_id, "drive +5 cm")
    assert "1" in {b.label for b in f.overlay(None, tf.INFO, numbered, T0, tp.K).boxes}


def test_the_rosio_hooks_reach_the_tracker():
    io = tf._io(tf._Feed(None))
    io._track(Screen(GRABBING, items=tuple(tp.TOP), selected=CAN.item_id))
    io.grab_doing(gp.PLOTTING)
    assert io.grab.hud().label == gp.PLOTTING
    io.grab_preview(corridor(), gp.TRYING, "path", 0, 4, "", CAN.item_id)
    assert io.grab.hud().label == "Checking path 1/4…"
