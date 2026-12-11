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
