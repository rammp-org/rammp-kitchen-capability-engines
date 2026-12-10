"""The button choice on the screen, offline: which dome a tap means (through the frame's layout, at RammpUI's image
size), the choose/confirm state, the wait at the staging pose against a fake ctx (taps, panel buttons, Stop, no UI,
no answer), and the labels' placement. Mock tests: nothing here ran on the robot or RammpUI."""

import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "capabilities/button_press"), str(ROOT / "shared/capability_ui")]

from capability_ui import panels  # noqa: E402
from capability_ui.panels import RunUI  # noqa: E402

from button_press import dome_choice  # noqa: E402
from button_press.dome_choice import CHOOSE, CONFIRM, LABELS, Chooser, Domes, map_tap, wait_for_choice  # noqa: E402
from button_press.dome_pattern import LAYOUT, NAMES  # noqa: E402

PITCH = 40.0
TOP_MID = (320.0, 180.0)


def frontal(pitch=PITCH, top_mid=TOP_MID, image_size=(640, 400)):
    px = {n: (top_mid[0] + pitch * LAYOUT[i][0], top_mid[1] + pitch * LAYOUT[i][1]) for i, n in enumerate(NAMES)}
    return Domes(px=px, s_px=pitch, s_mm=19.3, image_size=image_size)


def oblique():
    """The panel seen at a slant (a homography, as the pitched staging pose sees it): not an affine view."""
    H = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [640, 0], [640, 400], [0, 400]]),
        np.float32([[30, 10], [600, 0], [636, 400], [0, 380]]),
    )
    d = frontal()
    pts = cv2.perspectiveTransform(np.float32([d.px[n] for n in NAMES]).reshape(-1, 1, 2), H).reshape(-1, 2)
    return Domes(px={n: tuple(map(float, p)) for n, p in zip(NAMES, pts, strict=True)}, s_px=PITCH, s_mm=19.3), H


# ---------------------------------------------------------------- geometry


def test_every_dome_has_its_name_and_none_reads_as_the_panel_s_stop():
    assert set(LABELS) == set(NAMES)
    assert LABELS["start_30s"] == "Start 30s" and LABELS["stop_eco"] == "Stop/Eco" and LABELS["power_level"] == "Power"


def test_the_affine_fit_puts_each_disc_round_its_dome():
    d = frontal()
    for n in NAMES:
        disc = d.disc(n)
        assert np.allclose(disc.mean(axis=0), d.px[n], atol=1e-3)
        r = np.linalg.norm(disc - np.array(d.px[n]), axis=1)
        assert np.allclose(r, dome_choice.DOME_R * PITCH, atol=1e-3)


def test_a_tap_on_a_dome_picks_it_and_between_domes_the_nearest_within_the_slack():
    d = frontal()
    for n in NAMES:
        assert d.hit(d.px[n]).name == n
        assert d.hit(d.px[n]).how == "inside"
    u, v = d.px["timer_clock"]
    edge = dome_choice.DOME_R * PITCH
    near = d.hit((u + edge + 3.0, v))  # 3 px = 1.4 mm past the edge
    assert (near.name, near.how) == ("timer_clock", "near")
    far = d.hit((u + edge + 0.5 * PITCH, v))  # ~10 mm past the edge, nothing beyond it
    assert (far.name, far.how) == (None, "none")
    mid = np.mean([d.px["power_level"], d.px["wgt_time_defrost"]], axis=0) + (2.0, 0.0)  # just right of the middle
    assert d.hit(tuple(mid)).name == "wgt_time_defrost"


def test_a_fingertip_s_slack_on_screen_widens_the_near_zone():
    d = frontal()
    u, v = d.px["start_30s"]
    tap = (u, v + dome_choice.DOME_R * PITCH + 0.4 * PITCH)  # 7.7 mm below the edge: past the 5 mm slack
    assert d.hit(tap).name is None
    assert d.hit(tap, slack_px=0.45 * PITCH).name == "start_30s"


def test_an_oblique_view_still_names_each_dome_and_squashes_the_discs():
    d, _ = oblique()
    for n in NAMES:
        assert d.hit(d.px[n]).name == n
    w = np.ptp(d.disc("start_30s")[:, 0])
    h = np.ptp(d.disc("start_30s")[:, 1])
    assert w != pytest.approx(h, rel=0.02)


def test_the_crop_frames_all_five_discs_inside_the_image():
    d = frontal()
    x0, y0, x1, y1 = d.crop()
    for n in NAMES:
        bx0, by0, bx1, by1 = d.box(n)
        assert x0 <= bx0 and y0 <= by0 and bx1 <= x1 and by1 <= y1
    edge = frontal(top_mid=(40.0, 20.0))  # domes near the image's corner: the crop stays in the image
    ex0, ey0, ex1, ey1 = edge.crop()
    assert ex0 >= 0 and ey0 >= 0 and ex1 <= 640 and ey1 <= 400


# ---------------------------------------------------------------- through the frame layout


def layout_for(d):
    frame = pytest.importorskip("ramms_ui_tools.frame")
    return frame.compute_layout(640, 400, crop=d.crop(), aspect=1.0, height=720)


def event(layout, frame_xy, ui_size=(1080, 1080), stream="engine/overlay"):
    return {
        "type": "image_tapped",
        "stream_id": stream,
        "tap_point": [frame_xy[0] * ui_size[0] / layout.width, frame_xy[1] * ui_size[1] / layout.height],
        "image_size": list(ui_size),
    }


@pytest.mark.parametrize("view", ["frontal", "oblique"])
def test_a_tap_on_the_feed_maps_back_to_the_dome_under_the_finger(view):
    d = frontal() if view == "frontal" else oblique()[0]
    lay = layout_for(d)
    for n in NAMES:
        xy, frame_xy = map_tap(lay, event(lay, lay.to_frame(d.px[n])))
        assert np.allclose(xy, d.px[n], atol=0.6)  # RammpUI's 1080 px rounds to under a source px
        assert d.hit(xy, dome_choice.slack_source_px(lay)).name == n


def test_a_tap_on_a_band_is_off_the_picture_and_another_camera_s_tap_is_not_ours():
    d = frontal()
    lay = layout_for(d)
    xy, frame_xy = map_tap(lay, event(lay, (360.0, 20.0)))  # the title band
    assert xy is None and frame_xy == pytest.approx((360.0, 20.0))
    assert map_tap(lay, event(lay, lay.to_frame(d.px["start_30s"]), stream="camera/scene/color")) is None
    assert map_tap(lay, {"type": "button", "button_id": "stop"}) is None
    assert map_tap(None, event(lay, (360.0, 360.0))) is None


def test_the_fingertip_slack_is_32_px_of_the_720_frame_in_image_px():
    d = frontal()
    lay = layout_for(d)
    assert dome_choice.slack_source_px(lay) == pytest.approx(32.0 / lay.scale[0])


# ---------------------------------------------------------------- the choose / confirm state


def test_a_tap_picks_a_miss_keeps_the_pick_and_says_so_and_press_returns_it():
    d = frontal()
    c = Chooser(d)
    assert c.state == CHOOSE and c.title() == "Tap a button to press"
    message, buttons = c.panel()
    assert message.startswith("Which button should the arm press?") and "camera picture" in message
    assert [b["label"] for b in buttons] == [LABELS[n] for n in NAMES]
    assert "Stop" not in [b["label"] for b in buttons]  # the dome is Stop/Eco: never a second "Stop" button
    assert c.tap(d.px["stop_eco"], (0, 0), 1.0).name == "stop_eco"
    assert c.state == CONFIRM and c.title() == "Press Stop/Eco?" and c.how == "tap"
    assert c.panel() == ("Press Stop/Eco?", [dome_choice.PRESS, dome_choice.OTHER])
    assert c.mark.hit and c.mark.t == 1.0
    assert c.tap((5.0, 5.0), (0, 0), 2.0).name is None
    assert c.picked == "stop_eco" and not c.mark.hit
    assert c.info() == "No button there: still Stop/Eco"
    assert c.panel()[0] == "No button there: still Stop/Eco. Press Stop/Eco?"
    assert c.button("press") == "stop_eco"


def test_another_tap_switches_the_pick_and_choose_another_starts_again():
    d = frontal()
    c = Chooser(d)
    c.tap(d.px["stop_eco"], (0, 0), 0.0)
    c.tap(d.px["timer_clock"], (0, 0), 0.5)
    assert c.picked == "timer_clock" and c.note == ""
    assert c.button("other") is None and c.state == CHOOSE
    assert c.button("press") is None  # nothing picked: Press means nothing


def test_the_panel_s_buttons_choose_without_a_tap():
    c = Chooser(frontal(), taps=False)
    message, buttons = c.panel()
    assert "camera picture" not in message and message.endswith("Choose it here.")
    assert c.button("pick_wgt_time_defrost") is None
    assert (c.picked, c.how) == ("wgt_time_defrost", "panel")
    assert c.button("pick_nonsense") is None and c.picked == "wgt_time_defrost"
    assert c.button("press") == "wgt_time_defrost"


def test_a_tap_on_a_dome_s_name_picks_it():
    c = Chooser(frontal())
    c.label_at = lambda frame_xy: "timer_clock" if frame_xy == (50.0, 60.0) else None
    hit = c.tap((5.0, 5.0), (50.0, 60.0), 0.0)  # far from every disc, on Timer's pill
    assert (hit.name, hit.how, c.picked) == ("timer_clock", "label", "timer_clock")
    assert c.tap(None, (50.0, 60.0), 1.0).name == "timer_clock"  # a pill reaching over the letterbox: still it


def test_the_screen_finds_the_label_pill_under_a_tap_where_the_worker_draws_it():
    dome_screen = pytest.importorskip("button_press.dome_screen")
    if not dome_screen.HAVE_TOOLKIT:
        pytest.skip("ramms_ui_tools not installed")
    from ramms_ui_tools import Canvas

    d = frontal()
    lay = layout_for(d)
    screen = dome_screen.DomeScreen(None, None, None, print, print, "t")
    screen.feed, screen._discs, screen.chooser = FakeFeed(lay), dome_screen.discs_of(d), Chooser(d)
    canvas = Canvas(np.zeros((lay.height, lay.width, 3), np.uint8), bgr=False)
    for rect, name, _ in dome_screen.DomeLayer(screen._discs, None).label_rects(canvas, lay):
        assert screen._label_at(((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)) == name
    assert screen._label_at((5.0, 400.0)) is None


def test_a_tap_off_the_picture_asks_for_one_on_it():
    c = Chooser(frontal())
    assert c.tap(None, (100.0, 10.0), 0.0).how == "off"
    assert c.info() == "Tap on the picture: tap one of the buttons" and c.mark.in_frame
    assert c.panel()[0].startswith("Tap on the picture. Which button")


# ---------------------------------------------------------------- the wait at the staging pose


class Cancelled(Exception):
    pass


class FakeCtx:
    """As the engine's ctx: one held UI event; `script` is a list of events handed out one per poll, after the
    panel they wait for is sent (None: a poll with nothing new)."""

    def __init__(self, script=(), session=True):
        self.session = session
        self.script = list(script)
        self.sent = []
        self.progress_calls = []
        self._cancelled = threading.Event()

    def update_user_panel(self, panel_json=None, objects=None, selected_instance_id=None):
        self.sent.append(panel_json)
        return self.session

    def poll_ui_event(self):
        return self.script.pop(0) if self.script else None

    def cancel(self):
        self._cancelled.set()

    def cancelled(self):
        return self._cancelled.is_set()

    def checkpoint(self):
        if self.cancelled():
            raise Cancelled()

    def progress(self, phase, pct, message="", pausable=True):
        self.progress_calls.append(phase)


class FakeFeed:
    def __init__(self, layout):
        self.layout = layout


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(panels, "POLL_S", 0.0005)
    monkeypatch.setattr(dome_choice, "POLL_S", 0.001)


def ui_for(ctx):
    return RunUI(ctx, "Press a button", cancel=ctx.cancel)


def test_taps_then_press_return_the_tapped_dome():
    d = frontal()
    lay = layout_for(d)
    ctx = FakeCtx([None, event(lay, lay.to_frame(d.px["power_level"])), None, {"type": "button", "button_id": "press"}])
    got = wait_for_choice(ctx, ui_for(ctx), Chooser(d), FakeFeed(lay), title="Press a button")
    assert got == "power_level"
    first, picked = ctx.sent[0], next(p for p in ctx.sent if p["message"] == "Press Power?")
    assert [b["button_id"] for b in first["buttons"]][-1] == "stop" and first["title"] == "Press a button"
    assert [b["label"] for b in picked["buttons"]] == ["Press", "Choose another", "Stop"]


def test_the_panel_is_sent_only_when_it_changes():
    d = frontal()
    ctx = FakeCtx(
        [None] * 20
        + [{"type": "button", "button_id": "pick_start_30s"}]
        + [None] * 5
        + [{"type": "button", "button_id": "press"}]
    )
    assert wait_for_choice(ctx, ui_for(ctx), Chooser(d, taps=False), None, title="t") == "start_30s"
    assert len(ctx.sent) == 2  # the choice, then "Press Start 30s?" (a button ends the goal: sent again)


def test_no_ui_session_returns_none_at_once_and_the_run_presses_its_target():
    ctx = FakeCtx(session=False)
    assert wait_for_choice(ctx, ui_for(ctx), Chooser(frontal()), None, title="t") is None
    assert len(ctx.sent) == 1


def test_stop_cancels_the_action_and_the_arm_holds():
    ctx = FakeCtx([None, {"type": "button", "button_id": "stop"}])
    ui = ui_for(ctx)
    with pytest.raises(Cancelled):
        wait_for_choice(ctx, ui, Chooser(frontal()), None, title="t")
    assert ctx.cancelled() and ui.user_stopped


def test_no_choice_in_time_is_a_timeout_and_the_wait_keeps_the_run_alive_meanwhile():
    t = [0.0]

    def clock():
        t[0] += 7.0  # each poll: 7 s on
        return t[0]

    ctx = FakeCtx()
    beats = []
    with pytest.raises(TimeoutError, match="no button chosen"):
        wait_for_choice(
            ctx,
            ui_for(ctx),
            Chooser(frontal()),
            None,
            title="t",
            timeout_s=100.0,
            clock=clock,
            beat=lambda: beats.append(t[0]),
        )
    assert len(beats) >= 3  # every BEAT_S (20 s): the orchestrator cancels a run silent for 120 s


# ---------------------------------------------------------------- the picture


def test_labels_never_overlap_each_other_or_a_disc_and_stay_on_the_picture():
    dome_screen = pytest.importorskip("button_press.dome_screen")
    if not dome_screen.HAVE_TOOLKIT:
        pytest.skip("ramms_ui_tools not installed")
    from ramms_ui_tools import Canvas

    for d in (frontal(), oblique()[0], frontal(pitch=26.0)):
        lay = layout_for(d)
        canvas = Canvas(np.zeros((lay.height, lay.width, 3), np.uint8), bgr=False)
        for picked in (None, "start_30s", "wgt_time_defrost"):
            layer = dome_screen.DomeLayer(dome_screen.discs_of(d), picked)
            rects = layer.label_rects(canvas, lay)
            assert sorted(n for _, n, _ in rects) == sorted(NAMES)  # every dome labelled
            boxes = [lay.box_to_frame(d.box(n)) for n in NAMES]
            for i, (r, _, _) in enumerate(rects):
                x0, y0, x1, y1 = lay.shown
                assert x0 <= r[0] and y0 <= r[1] and r[2] <= x1 and r[3] <= y1
                for r2, _, _ in rects[i + 1 :]:
                    assert not overlaps(r, r2)
                for b in boxes:
                    assert not overlaps(r, b)


def test_the_frames_render_and_pickle_for_the_worker():
    dome_screen = pytest.importorskip("button_press.dome_screen")
    if not dome_screen.HAVE_TOOLKIT:
        pytest.skip("ramms_ui_tools not installed")
    import pickle

    from ramms_ui_tools import render

    d = frontal()
    c = Chooser(d)
    c.tap(d.px["start_30s"], (0, 0), 0.0)
    discs = dome_screen.discs_of(d)
    img = np.full((400, 640, 3), 200, np.uint8)
    for ov in (
        dome_screen.choose_overlay(c, discs, d.crop(), 0.1),
        dome_screen.pressing_overlay("start_30s", discs, d.crop(), "Pressing the button"),
    ):
        ov = pickle.loads(pickle.dumps(ov))
        frame = render(img, ov, bgr=False, aspect=1.0, height=720)
        assert frame.shape == (720, 720, 3)
    u, v = (int(round(x)) for x in layout_for(d).to_frame(d.px["start_30s"]))
    assert tuple(frame[v, u]) != (200, 200, 200)  # the chosen dome is drawn over the picture


def overlaps(a, b):
    return min(a[2], b[2]) - max(a[0], b[0]) > 0.5 and min(a[3], b[3]) - max(a[1], b[1]) > 0.5


def test_the_screen_streams_taps_and_chooses_then_shows_the_press_and_hides_at_the_end(monkeypatch):
    """DomeScreen end to end with the real Feed (drawn in-process here): the overlay is shown, frames are published,
    a tap on the published frame picks the dome, Press returns it, the steps after are words on the frame, close()
    hides the overlay and stops listening to the camera."""
    dome_screen = pytest.importorskip("button_press.dome_screen")
    if not dome_screen.HAVE_TOOLKIT:
        pytest.skip("ramms_ui_tools not installed")
    import time

    from ramms_ui_tools import InProcessRenderer, ros

    monkeypatch.setattr(ros, "_encode_like_source", lambda frame, bgr, source: frame)  # no sensor_msgs needed

    d = frontal()
    lay = layout_for(d)
    tap = event(lay, lay.to_frame(d.px["timer_clock"]))
    ctx = FakeCtx([None] * 30 + [tap] + [None] * 5 + [{"type": "button", "button_id": "press"}])
    published, visible = [], []
    ctx.publish_overlay_image = lambda img: published.append(img) or True
    ctx.set_overlay_visible = lambda v: visible.append(v) or True

    class Per:
        listener = "unset"

        def on(self, name, fn):
            Per.listener = fn

    class Holder:
        def get(self, timeout_s):
            return InProcessRenderer()

    frame = SimpleImage(np.full((400, 640, 3), 180, np.uint8))
    screen = dome_screen.DomeScreen(ctx, ui_for(ctx), Holder(), lambda m: None, lambda m: None, "Press a button")
    real_wait = dome_choice.wait_for_choice

    def wait_for_frames(*a, **k):  # the tap is aimed at a published frame: wait for the first
        t0 = time.monotonic()
        while screen.feed.layout is None and time.monotonic() - t0 < 5:
            time.sleep(0.01)
        return real_wait(*a, **dict(k, timeout_s=10.0))

    monkeypatch.setattr(dome_choice, "wait_for_choice", wait_for_frames)
    got = screen.choose(SimpleRun(Per()), d, frame)
    assert got == "timer_clock" and screen.chooser.how == "tap"
    assert visible == [True] and published and Per.listener is None  # the press keeps the chosen picture
    screen.progress("Pressing the button")
    screen.close()
    screen.close()
    assert visible == [True, False] and screen.feed is None


class SimpleImage:
    """A sensor_msgs/Image stand-in, as ramms_ui_tools.ros.image_array reads it."""

    def __init__(self, rgb):
        self.height, self.width = rgb.shape[:2]
        self.encoding, self.step, self.data = "rgb8", self.width * 3, rgb.tobytes()
        self.header = None


class SimpleRun:
    def __init__(self, per):
        self.per = per


def test_an_engine_without_overlay_calls_chooses_on_the_panel_s_buttons():
    dome_screen = pytest.importorskip("button_press.dome_screen")
    ctx = FakeCtx([None, {"type": "button", "button_id": "pick_start_30s"}, {"type": "button", "button_id": "press"}])
    warned = []
    screen = dome_screen.DomeScreen(ctx, ui_for(ctx), None, lambda m: None, warned.append, "Press a button")
    assert screen.choose(SimpleRun(None), frontal(), None) == "start_30s"
    assert screen.feed is None and not screen.chooser.taps and any("overlay" in w for w in warned)
    assert "camera picture" not in ctx.sent[0]["message"]
