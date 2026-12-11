"""shelf_io's feed: the published Image's data is an array.array('B'), which rclpy's setter takes
as it is (given bytes it checks every byte in Python: the 12-08 chair run's 380 ms frames)."""

import array
import sys
import types

import numpy as np
import pytest

# shelf_io imports the arm's module: stubbed for the import only (test_lookat stubs it fully)
_stubbed = "rammp_arm" not in sys.modules
if _stubbed:
    sys.modules["rammp_arm"] = types.SimpleNamespace(FRAME="arm_mount")
from fridge_peering_mode import shelf_io  # noqa: E402

if _stubbed:
    del sys.modules["rammp_arm"]


def test_image_data_is_an_unsigned_byte_array_of_the_pixels():
    frame = np.random.default_rng(0).integers(0, 256, (72, 72, 3), dtype=np.uint8)
    data = shelf_io.image_data(frame)
    assert isinstance(data, array.array) and data.typecode == "B"
    assert bytes(data) == frame.tobytes()


def test_image_data_of_a_view_is_its_pixels_in_order():
    frame = np.arange(10 * 12 * 3, dtype=np.uint8).reshape(10, 12, 3)
    view = frame[2:8, 3:9]  # not contiguous
    assert bytes(shelf_io.image_data(view)) == np.ascontiguousarray(view).tobytes()


# ------------------------------------------------------------------ pan_live: live or the photo

import test_pan as tp  # noqa: E402
from fridge_peering_mode import pan  # noqa: E402
from fridge_peering_mode.shelf_view import CHOOSING, Screen  # noqa: E402


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, m, **kw):
        self.lines.append(m)

    warning = info


class _Engine:
    def __init__(self, now_ns):
        self.now_ns, self.log = now_ns, _Log()

    def get_logger(self):
        return self.log

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=self.now_ns))


def _frame(t_ns, w=tp.W, h=tp.H):
    stamp = types.SimpleNamespace(sec=t_ns // 10**9, nanosec=t_ns % 10**9)
    return types.SimpleNamespace(
        width=w, height=h, header=types.SimpleNamespace(stamp=stamp, frame_id="cam")
    )


def _feed(now_ns, tf):
    """A ShelfFeed on fakes; `tf`: {stamp ns: T_cam_S} (a stamp missing: TF has no pose for it)."""
    cfg = {
        "ui_overlay_hz": 15.0,
        "pan_live": True,
        "feed_live_max_age_s": 1.0,
        "pan_max_zoom": 2.0,
        "pan_margin": 0.05,
        "wrist_color_topic": "c",
        "wrist_camera_info_topic": "i",
    }
    f = shelf_io.ShelfFeed(_Engine(now_ns), None, cfg, None, tp.FRONT)
    f._T_at = lambda image: tf.get(shelf_io.stamp_ns(image))
    return f


INFO = types.SimpleNamespace(k=list(tp.K.ravel()), width=tp.W, height=tp.H)
STILL = pan.Still("the photo", tp.OVERVIEW.T_cam_S, tp.K, tp.W, tp.H)
SCREEN = Screen(CHOOSING, items=tuple(tp.TOP), selected="can_1", still=STILL, crop=(1, 2, 3, 4))
S = 10**9


def test_the_feed_shows_the_live_frame_with_its_own_boxes():
    T = tp.turned(tp.OVERVIEW, 4.0)
    f = _feed(10 * S, {10 * S - S // 10: T})
    f._on_image(_frame(10 * S - S // 10))
    image, T_got, _, view = f.source(None, INFO, SCREEN)
    assert image.header.stamp.sec == 9 and np.allclose(T_got, T) and not view.why
    assert view.boxes == tp.live(T).boxes and view.crop == tp.live(T).crop


def test_the_newest_frame_tf_has_reached_is_shown():
    old, new = 10 * S - S // 5, 10 * S - S // 50  # the newest is ahead of TF
    f = _feed(10 * S, {old: tp.OVERVIEW.T_cam_S})
    f._on_image(_frame(old))
    f._on_image(_frame(new))
    image, *_ = f.source(None, INFO, SCREEN)
    assert shelf_io.stamp_ns(image) == old


@pytest.mark.parametrize(
    "frames, tf, why",
    [
        ([10 * S - 3 * S // 2], "all", "1.50 s old"),  # a stale frame: the photo
        ([10 * S - S // 10], {}, "no TF"),  # TF has no pose at its stamp: the photo
        ([], "all", "no live frame"),
    ],
)
def test_a_stale_frame_or_tf_shows_the_photo(frames, tf, why):
    tf = {t: tp.OVERVIEW.T_cam_S for t in frames} if tf == "all" else tf
    f = _feed(10 * S, tf)
    for t in frames:
        f._on_image(_frame(t))
    image, T, K, view = f.source(None, INFO, SCREEN)
    assert image == "the photo" and view is None and T is STILL.T_cam_S
    assert any(why in m for m in f._log.lines)


def test_a_box_leaving_the_live_frame_shows_the_photo_and_is_logged():
    f = _feed(10 * S, {10 * S: tp.turned(tp.OVERVIEW, -30.0)})
    f._on_image(_frame(10 * S))
    assert f.source(None, INFO, SCREEN)[0] == "the photo"
    assert any("out of the live frame" in m for m in f._log.lines)


def test_pan_live_off_shows_the_photo():
    f = _feed(10 * S, {10 * S: tp.OVERVIEW.T_cam_S})
    f._live = False
    f._on_image(_frame(10 * S))
    assert f.source(None, INFO, SCREEN)[0] == "the photo"


def test_a_live_frame_is_held_through_a_stream_gap():
    # the twin's 10 Hz stream: 158 ms old at draw (median), gaps of 400-500 ms; held up to 1 s
    f = _feed(10 * S, {10 * S - S // 2: tp.OVERVIEW.T_cam_S})
    f._on_image(_frame(10 * S - S // 2))
    image, *_ = f.source(None, INFO, SCREEN)
    assert image != "the photo" and not f._log.lines


def test_back_to_live_only_after_two_fresh_frames_in_a_row():
    T = tp.OVERVIEW.T_cam_S
    tf = {}
    f = _feed(10 * S, tf)
    f._on_image(_frame(8 * S))  # 2 s old: the photo
    assert f.source(None, INFO, SCREEN)[0] == "the photo"
    for k, (t, want_live) in enumerate(
        [(10 * S, False), (10 * S, False), (10 * S + S // 10, True), (10 * S + S // 5, True)]
    ):
        f._engine.now_ns = t + S // 50
        tf[t] = T
        f._on_image(_frame(t))
        got = f.source(None, INFO, SCREEN)[0]
        assert (got != "the photo") == want_live, k  # the same frame twice counts once
    assert sum("live again" in m for m in f._log.lines) == 1
    # a frame that fails breaks the run: two more fresh ones are needed
    f._engine.now_ns = 12 * S  # the stream stops: the photo
    assert f.source(None, INFO, SCREEN)[0] == "the photo"
    for k, (t, T_t, want_live) in enumerate(
        [
            (12 * S, T, False),  # 1 fresh
            (12 * S + S // 10, tp.turned(tp.OVERVIEW, -30.0), False),  # a box leaves: run broken
            (12 * S + S // 5, T, False),  # 1 fresh again
            (12 * S + 3 * S // 10, T, True),  # 2 in a row: live
        ]
    ):
        f._engine.now_ns = t + S // 50
        tf[t] = T_t
        f._on_image(_frame(t))
        assert (f.source(None, INFO, SCREEN)[0] != "the photo") == want_live, k


# ------------------------------------------------------------------ drawing, taps, the guides

from fridge_peering_mode import drive_guide as dg  # noqa: E402
from fridge_peering_mode import grab_progress as gp  # noqa: E402


class _Img:
    """sensor_msgs/Image enough for the feed: rgb8 pixels and a header."""

    def __init__(self, arr=None):
        self.header = types.SimpleNamespace(
            frame_id="cam", stamp=types.SimpleNamespace(sec=0, nanosec=0)
        )
        if arr is not None:
            self.height, self.width = arr.shape[:2]
            self.encoding, self.step, self.data = "rgb8", arr.shape[1] * 3, arr.tobytes()


@pytest.fixture
def drawn(monkeypatch):
    """A ShelfFeed drawing in-process on the photo (pan_live off), sensor_msgs stubbed."""
    msg = types.SimpleNamespace(Image=_Img)
    monkeypatch.setitem(sys.modules, "sensor_msgs", types.SimpleNamespace(msg=msg))
    monkeypatch.setitem(sys.modules, "sensor_msgs.msg", msg)
    f = _feed(10 * S, {})
    f._live = False
    arr = np.full((tp.H, tp.W, 3), 90, np.uint8)
    still = pan.Still(_Img(arr), tp.OVERVIEW.T_cam_S, tp.K, tp.W, tp.H)
    screen = Screen(CHOOSING, items=tuple(tp.TOP), selected="can_1", still=still, hints=("x",))
    return f, screen


def test_the_frame_is_drawn_square_and_remembers_its_boxes_for_taps(drawn):
    f, screen = drawn
    times = {}
    out = f.frame(None, INFO, screen, times)
    assert (out.width, out.height, out.encoding) == (720, 720, "rgb8")
    assert {"source", "boxes", "draw", "message"} <= set(times)
    layout, boxes = f._shown
    assert {i for i, _ in boxes} == {i.item_id for i in tp.TOP}
    assert isinstance(f._renderer, shelf_io.InProcess)


def test_a_tap_on_a_box_picks_its_item_through_the_frame_layout(drawn):
    f, screen = drawn
    f.frame(None, INFO, screen)
    layout, boxes = f._shown
    for item_id, b in boxes:
        cx, cy = layout.to_frame(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
        assert f.tap((cx, cy)) == item_id
        # RammpUI may report another size for the same frame: scaled back
        assert f.tap((cx * 1.5, cy * 1.5), (1080, 1080)) == item_id
    assert f.tap((360, 20)) is None  # the title band
    assert f._ripple is not None and f._ripple[1] is False


def test_a_tap_draws_a_ripple_for_half_a_second(drawn):
    f, screen = drawn
    f.frame(None, INFO, screen)
    f.tap((360, 360))
    assert any(
        type(x).__name__ == "TapRipple" for x in f.overlay(None, INFO, screen, boxes=[]).layers
    )
    f._ripple = (f._ripple[0], True, f._ripple[2] - 1.0)
    assert not f.overlay(None, INFO, screen, boxes=[]).layers


def test_no_tap_before_the_first_frame():
    assert _feed(10 * S, {}).tap((10, 10)) is None


def test_pick_box_inside_smallest_then_nearest_within_radius():
    boxes = (("big", (0, 0, 100, 100)), ("small", (40, 40, 60, 60)), ("far", (200, 0, 220, 20)))
    assert shelf_io.pick_box(boxes, (50, 50)) == "small"
    assert shelf_io.pick_box(boxes, (10, 10)) == "big"
    assert shelf_io.pick_box(boxes, (190, 10), radius=12) == "far"
    assert shelf_io.pick_box(boxes, (150, 10), radius=12) is None


def test_the_guide_is_drawn_over_the_screen(drawn):
    f, screen = drawn
    f.set_guide(dg.Guides().drive(1.2, 1.4))
    ov = f.overlay(None, INFO, screen, boxes=[])
    assert ov.title == "Drive closer" and ov.hints == ()
    assert any(isinstance(x, dg.DriveBand) for x in ov.layers)
    f.frame(None, INFO, screen)  # draws
    f.set_guide(None)
    assert f.overlay(None, INFO, screen, boxes=[]).hints == ("x",)


def test_a_still_is_decoded_once(drawn, monkeypatch):
    f, screen = drawn
    calls = []
    real = shelf_io.image_array
    monkeypatch.setattr(shelf_io, "image_array", lambda m: calls.append(m) or real(m))
    for _ in range(3):
        f.frame(None, INFO, screen)
    assert len(calls) == 1


def test_sparkles_only_when_drawn_in_the_worker(drawn):
    f, screen = drawn
    scan = Screen("scanning")
    f._sparkles = True
    assert f.overlay(None, INFO, scan).scan_sparkles is False  # in-process: never
    f._renderer = types.SimpleNamespace(in_worker=True)
    assert f.overlay(None, INFO, scan).scan_sparkles is True
    assert f.overlay(None, INFO, scan).scan_text == "Scanning the fridge"


def test_feed_renderer_off_draws_in_process():
    r = shelf_io.FeedRenderer(False, _Log())
    out = r.render(np.zeros((40, 64, 3), np.uint8), shelf_io.annotate.Overlay(), bgr=False)
    assert out.shape == (40, 64, 3) and not r.in_worker
    assert any("engine's process" in m for m in r._log.lines)


def test_feed_renderer_draws_the_same_frame_in_its_worker():
    r = shelf_io.FeedRenderer(True, _Log())
    try:
        img = np.random.default_rng(1).integers(0, 256, (120, 200, 3), dtype=np.uint8)
        ov = shelf_io.annotate.Overlay(
            title="Row 1 of 2", boxes=(shelf_io.annotate.Box((20, 20, 80, 90), "can", True),)
        )
        got = r.render(img, ov, bgr=False, aspect=1.0, height=240)
        assert r.in_worker
        want = shelf_io.annotate.render(img, ov, bgr=False, aspect=1.0, height=240)
        assert np.array_equal(got, want)
    finally:
        r.close()


# ------------------------------------------------------------------ RosIo's UI events


class _Feed:
    def __init__(self, item_id):
        self.item_id, self.taps, self.guides = item_id, [], []

    def tap(self, point, size):
        self.taps.append((tuple(point), size))
        return self.item_id

    def set_guide(self, g):
        self.guides.append(g)


def _io(feed):
    """A RosIo without ROS: only what on_event, tapped and the guides use."""
    import threading
    from collections import deque

    io = object.__new__(shelf_io.RosIo)
    io._feed, io._log, io._lock = feed, _Log(), threading.Lock()
    io._buttons, io._taps, io._panel = deque(), deque(), None
    io._closed, io._panels_done = threading.Event(), threading.Event()
    io._guides, io._guide_said, io._guide_last, io.sent = dg.Guides(), None, None, []
    io.grab = gp.GrabTracker()
    io._send = lambda text, buttons, bar=None, again=False: io.sent.append((text, buttons))
    return io


def test_a_tap_on_the_overlay_feed_queues_the_item_under_it():
    io = _io(_Feed("cup_1"))
    tap = {"type": "image_tapped", "stream_id": "engine/overlay", "tap_point": [300, 400]}
    io.on_event(dict(tap, image_size=[720, 720]))
    assert io._feed.taps == [((300, 400), [720, 720])]
    assert io.tapped() == "cup_1" and io.tapped() is None
    io.on_event(dict(tap, stream_id="scene"))  # another camera's tap: not ours
    io.on_event({"type": "object_tapped", "instance_id": "x"})
    assert len(io._feed.taps) == 1 and io.tapped() is None


def test_a_tap_on_nothing_queues_nothing():
    io = _io(_Feed(None))
    io.on_event({"type": "image_tapped", "tap_point": [1, 2], "image_size": [720, 720]})
    assert io.tapped() is None and any("no item there" in m for m in io._log.lines)


def test_show_drive_and_backoff_go_to_the_feed_and_the_panel_once_per_wording():
    io = _io(_Feed(None))
    g = io.show_drive(1.2, 1.5)
    assert io._feed.guides[-1] is g and io.sent == [(g.sentence, ())]
    io.show_drive(1.2, 1.49)  # the same words: the panel is not sent again
    assert len(io.sent) == 1
    io.show_drive(1.2, 1.21)
    assert io.sent[-1][0] == "Stop here."
    b = io.show_backoff(0.3, panel=False)
    assert io._feed.guides[-1] is b and len(io.sent) == 2
    io.clear_guide()
    assert io._feed.guides[-1] is None
