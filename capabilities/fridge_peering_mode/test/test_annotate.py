"""annotate: shelf view's drawing on the wrist feed (the demo's UI toolkit, ramms_ui_tools:
RammpUI's look, a square frame). No ROS."""

import time

import numpy as np
import pytest

pytest.importorskip("PIL")

from fridge_peering_mode import annotate as an  # noqa: E402
from fridge_peering_mode.annotate import Box, Overlay, render, row_title  # noqa: E402
from ramms_ui_tools.canvas import Canvas  # noqa: E402

YELLOW = (0xF4, 0xB2, 0x31)  # the selected item, the countdown's fill
BLUE = (0x4B, 0x6A, 0xB3)  # every other item
BAND = (0x49, 0x54, 0x6E)  # both bands
GOLD = (255, 194, 61)  # the scan line's core
MAGENTA = (255, 0, 255)  # a source colour nothing draws
H, W = 360, 640  # the source: 16:9 like the wrist camera
SQ = {"aspect": 1.0, "height": 720}  # the feed's frame: ui_overlay_aspect, ui_overlay_height_px
HINTS = ("< > item", "^ v row", "hold at an end to exit")


def src(colour=(0, 0, 0), h=H, w=W):
    img = np.empty((h, w, 3), np.uint8)
    img[:] = colour
    return img


def count(img, rgb, tol=0):
    return int(np.sum(np.all(np.abs(img.astype(int) - np.array(rgb)) <= tol, axis=-1)))


def bands(out):
    """(title band rows, info band rows): from the top / bottom while the rows are all band."""

    def run(rows):
        n = 0
        for y in rows:
            if count(out[y : y + 1], MAGENTA, 2):
                break
            n += 1
        return n

    return run(range(out.shape[0])), run(range(out.shape[0] - 1, -1, -1))


def test_input_unchanged_and_the_frame_is_square():
    img = src(MAGENTA)
    before = img.copy()
    out = render(
        img, Overlay(title=row_title(0, 2), hints=HINTS, crop=(100, 50, 500, 300)), bgr=False, **SQ
    )
    assert np.array_equal(img, before)
    assert out.shape == (720, 720, 3) and out.dtype == np.uint8


def test_without_an_aspect_the_frame_is_the_source_size():
    assert render(src(), Overlay(), bgr=True).shape == (H, W, 3)
    assert an.frame_size(360, 640, 1.0, 720) == (720, 720)
    assert an.frame_size(360, 640, 0.75, 800) == (800, 600)


@pytest.mark.parametrize("crop", [None, (0, 0, 320, 180), (300, 100, 640, 360)])
def test_the_bands_are_never_over_the_image(crop):
    out = render(src(MAGENTA), Overlay(title="Row 1 of 2", hints=HINTS, crop=crop), bgr=False, **SQ)
    top, bottom = bands(out)
    assert top >= 70 and bottom >= 70  # ~78 px each at 720
    assert count(out[top : 720 - bottom], MAGENTA) > 0
    assert count(out[:top], BAND) > 0 and count(out[720 - bottom :], BAND) > 0


def test_a_pan_crop_fills_the_square_area():
    # a 2x zoom of a 16:9 image is widened to the area's shape: no letterbox left or right
    out = render(src(MAGENTA), Overlay(hints=HINTS, crop=(160, 90, 480, 270)), bgr=False, **SQ)
    top, bottom = bands(out)
    mid = out[top + 5 : 720 - bottom - 5]
    assert count(mid[:, :3], MAGENTA) == mid.shape[0] * 3  # the left edge is image
    assert count(mid[:, -3:], MAGENTA) == mid.shape[0] * 3


def test_fit_region_widens_the_crop_inside_the_image():
    r = an.fit_region((160, 90, 480, 270), 640, 360, 720, 564)
    assert r[2] - r[0] == pytest.approx((r[3] - r[1]) * 720 / 564)
    assert 0 <= r[0] and r[2] <= 640 and 0 <= r[1] and r[3] <= 360
    assert r[0] <= 160 and r[2] >= 480  # the crop is inside it
    full = an.fit_region(None, 640, 360, 720, 564)
    assert full == (0.0, 0.0, 640.0, 360.0)  # the whole image: letterboxed, nothing cut


def test_selected_item_is_yellow_others_blue_in_the_channel_order():
    ov = Overlay(boxes=(Box((100, 100, 200, 250), "cup"), Box((300, 100, 400, 250), "can", True)))
    rgb = render(src(), ov, bgr=False, **SQ)
    bgr = render(src(), ov, bgr=True, **SQ)
    assert count(rgb, YELLOW) > 200 and count(rgb, BLUE) > 200
    assert np.array_equal(bgr, rgb[..., ::-1])


def test_a_box_fully_outside_is_skipped():
    for xyxy in ((-300, -300, -10, -10), (W + 5, 10, W + 200, 100)):
        out = render(src(), Overlay(boxes=(Box(xyxy, "can", True),)), bgr=False, **SQ)
        assert count(out, YELLOW) == 0


def test_the_crop_maps_boxes_through_it():
    # a box at the crop's centre lands at the image area's centre
    ov = Overlay(
        boxes=(Box((300, 160, 340, 200), "", True),), hints=HINTS, crop=(160, 90, 480, 270)
    )
    out = render(src(), ov, bgr=False, **SQ)
    ys, xs = np.nonzero(np.all(out == np.array(YELLOW, np.uint8), axis=-1))
    top, bottom = 78, 78
    assert abs(xs.mean() - 360) < 6 and abs(ys.mean() - (top + (720 - top - bottom) / 2)) < 6


def test_a_label_pill_stays_in_the_image_area():
    ov = Overlay(
        boxes=(Box((0, 0, 100, 120), "food container", True),), hints=HINTS, title="Row 1 of 2"
    )
    out = render(src(MAGENTA), ov, bgr=False, **SQ)
    # the image area is between the 78 px bands (the toolkit may set a pill on the letterbox)
    assert count(out[78:642], YELLOW) > 0
    assert count(out[:78], YELLOW) == 0 and count(out[642:], YELLOW) == 0


def test_every_hint_is_drawn_whole(monkeypatch):
    spans = []
    real = Canvas.blit

    def blit(self, alpha, x, y, rgb, split=None, rgb2=None):
        spans.append((x, x + alpha.shape[1], self.w))
        return real(self, alpha, x, y, rgb, split, rgb2)

    monkeypatch.setattr(Canvas, "blit", blit)
    for size in (
        {"aspect": 1.0, "height": 720},
        {"aspect": 1.0, "height": 360},
        {"aspect": 0.75, "height": 480},
    ):
        spans.clear()
        render(src(), Overlay(hints=HINTS), bgr=False, **size)
        assert len(spans) >= 6 and all(0 <= a and b <= w for a, b, w in spans)


@pytest.mark.parametrize("side", ["left", "right", "up", "down"])
def test_the_exit_countdown_fills_the_info_band_in_every_direction(side):
    def lit(f):
        out = render(src(), Overlay(hints=HINTS, countdown=an.countdown(side, f)), bgr=False, **SQ)
        return count(out[650:], YELLOW)

    a, b, c = lit(0.0), lit(0.4), lit(0.9)
    assert a == 0 < b < c


def test_unknown_countdown_direction():
    with pytest.raises(ValueError):
        an.countdown("sideways", 0.5)
    assert an.countdown("down", 1.4) == an.Countdown(1.0, "Hold v to exit")


def test_scan_line_glows_golden_down_the_image():
    for phase in (0.2, 0.6):
        out = render(src(), Overlay(scanning=phase), bgr=False, **SQ)
        col = out[:, 5].astype(int)
        core = [y for y in range(720) if tuple(col[y]) == GOLD]
        assert core
        y = core[len(core) // 2]
        assert col[y - 12].sum() > col[y + 12].sum() > 0  # the trail above outlasts the bloom
    early = [
        y
        for y in range(720)
        if tuple(render(src(), Overlay(scanning=0.2), bgr=False, **SQ)[y, 5]) == GOLD
    ]
    assert early[0] < core[0]  # it moves down with the phase


def test_scanning_title_and_message_in_the_band():
    ov = Overlay(scanning=0.3, scan_text=an.SCANNING_TEXT)
    out = render(src(MAGENTA), ov, bgr=False, **SQ)
    assert count(out[:78], (255, 255, 255), 10) > 50  # "Scanning the fridge"
    out = render(
        src(MAGENTA), Overlay(message="Let go of the joystick to drive. " * 4), bgr=False, **SQ
    )
    assert count(out[650:], (255, 255, 255), 10) > 50  # shrunk to fit, in the band


def test_text_is_rendered_once_per_string():
    an.text_alpha.cache_clear()
    render(src(), Overlay(hints=HINTS, title="Row 1 of 2"), bgr=False, **SQ)
    misses = an.text_alpha.cache_info().misses
    render(src(), Overlay(hints=HINTS, title="Row 1 of 2"), bgr=False, **SQ)
    assert an.text_alpha.cache_info().misses == misses


def test_grey_input():
    grey = np.full((H, W), 128, np.uint8)
    out = render(grey, Overlay(boxes=(Box((200, 150, 400, 300), "cup", True),)), bgr=True, **SQ)
    assert out.shape == (720, 720, 3) and count(out, YELLOW[::-1]) > 0


def test_row_title():
    assert row_title(0, 2) == "Row 1 of 2"
    assert row_title(2, 3) == "Row 3 of 3"


def test_render_720p_is_fast():
    img = (np.random.default_rng(0).integers(0, 256, (720, 1280, 3))).astype(np.uint8)
    ov = Overlay(
        boxes=tuple(Box((60 + 200 * i, 200, 220 + 200 * i, 420), "cup", i == 2) for i in range(6)),
        title=row_title(1, 2),
        hints=HINTS,
        message="Can't reach the cup",
        countdown=an.countdown("down", 0.4),
        crop=(100, 60, 1180, 668),
    )
    render(img, ov, bgr=True, **SQ)  # warm up (text cached)
    n = 10
    t0 = time.perf_counter()
    for _ in range(n):
        render(img, ov, bgr=True, **SQ)
    assert (time.perf_counter() - t0) / n < 0.020
