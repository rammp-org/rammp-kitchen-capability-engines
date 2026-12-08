"""annotate: shelf view's drawing on the wrist feed. No ROS."""

import time

import numpy as np
import pytest
from fridge_peering_mode.annotate import Box, Overlay, render, row_title

ACCENT = (226, 104, 60)  # alex-style dark accent #e2683c, RGB
ITEM = (47, 98, 232)  # series blue #2f62e8: every other item
EXIT_FILL = (224, 58, 47)  # series red #e03a2f: the countdown's filled arc
SCAN = (255, 194, 61)  # golden #FFC23D: the scan line's core
H, W = 480, 640


def black(h=H, w=W):
    return np.zeros((h, w, 3), np.uint8)


def noise(h=H, w=W, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def full_overlay(crop=None):
    return Overlay(
        boxes=(
            Box((40, 60, 160, 220), "cup"),
            Box((220, 80, 380, 260), "food container", selected=True),
            Box((420, 90, 560, 250), "can"),
        ),
        title=row_title(0, 2),
        hints=("< > item", "^ v row", "hold to exit"),
        message="Can't reach the bottom row",
        countdown=("right", 0.6),
        scanning=0.3,
        crop=crop,
    )


def is_colour(px, rgb):
    return tuple(int(v) for v in px) == rgb


def count(img, rgb):
    return int(np.all(img == np.array(rgb, np.uint8), axis=-1).sum())


def test_input_unchanged():
    img = noise()
    before = img.copy()
    render(img, full_overlay(crop=(100, 50, 500, 350)), bgr=False)
    assert np.array_equal(img, before)


def test_shape_and_dtype():
    for h, w in ((480, 640), (720, 1280)):
        out = render(noise(h, w), full_overlay(), bgr=True)
        assert out.shape == (h, w, 3)
        assert out.dtype == np.uint8


def test_empty_overlay_returns_an_equal_copy():
    img = noise()
    out = render(img, Overlay(), bgr=False)
    assert np.array_equal(out, img)
    assert not np.shares_memory(out, img)


def test_selected_box_carries_the_accent_in_the_image_channel_order():
    ov = Overlay(boxes=(Box((200, 150, 400, 350), "cup", selected=True),))
    rgb = render(black(), ov, bgr=False)
    bgr = render(black(), ov, bgr=True)
    assert is_colour(rgb[250, 200], ACCENT)  # on the left edge
    assert is_colour(bgr[250, 200], ACCENT[::-1])
    assert np.array_equal(bgr, rgb[..., ::-1])


def test_unselected_box_is_not_the_accent():
    out = render(black(), Overlay(boxes=(Box((200, 150, 400, 350), "cup"),)), bgr=False)
    assert out[250, 200].any()
    assert count(out, ACCENT) == 0


def test_label_tag_goes_inside_the_box_rather_than_under_the_title():
    box = Box((10, 80, 200, 300), "food container")
    alone = render(black(), Overlay(boxes=(box,)), bgr=False)
    titled = render(black(), Overlay(boxes=(box,), title=row_title(0, 2)), bgr=False)
    assert is_colour(alone[70, 13], ITEM)  # the tag (its padding) above the box
    assert not alone[90, 13].any()
    assert is_colour(titled[90, 13], ITEM)  # the tag inside the box's top


def test_box_fully_outside_is_skipped():
    img = noise()
    for xyxy in ((-300, -300, -10, -10), (W + 5, 10, W + 200, 100), (10, H, 100, H + 50)):
        out = render(img, Overlay(boxes=(Box(xyxy, "can", selected=True),)), bgr=False)
        assert np.array_equal(out, img)


def test_box_partly_outside_is_clipped():
    out = render(
        black(), Overlay(boxes=(Box((-80, -60, 150, 200), "cup", selected=True),)), bgr=False
    )
    assert is_colour(out[100, 150], ACCENT)  # the right edge, inside the image
    assert is_colour(out[100, 0], ACCENT)  # the left edge lands on the image border


def test_crop_rescales_to_the_source_size():
    img = black()
    img[: H // 2, : W // 2] = (10, 200, 30)  # the top-left quadrant
    out = render(img, Overlay(crop=(0, 0, W // 2, H // 2)), bgr=False)
    assert out.shape == img.shape
    assert np.all(out == np.array((10, 200, 30), np.uint8))


def test_crop_maps_boxes_through_it():
    # crop (160, 120)-(480, 360) is scaled by 2: source x=200 lands at 80, y=240 at 240
    ov = Overlay(
        boxes=(Box((200, 200, 300, 300), "cup", selected=True),), crop=(160, 120, 480, 360)
    )
    out = render(black(), ov, bgr=False)
    assert is_colour(out[260, 80], ACCENT)  # mapped left edge
    assert is_colour(out[260, 280], ACCENT)  # mapped right edge
    assert not is_colour(out[230, 200], ACCENT)  # where the unmapped box would be


def test_countdown_fills_with_the_fraction():
    def fill(f, side="left"):
        return render(black(), Overlay(countdown=(side, f)), bgr=False)

    empty, half, full = (count(fill(f), EXIT_FILL) for f in (0.0, 0.5, 1.0))
    assert empty == 0
    assert 0 < half < full
    for side, check in (
        ("left", lambda ys, xs: xs.mean() < W / 4),
        ("right", lambda ys, xs: xs.mean() > 3 * W / 4),
        ("up", lambda ys, xs: ys.mean() < H / 3),
        ("down", lambda ys, xs: ys.mean() > 2 * H / 3),
    ):
        ys, xs = np.nonzero(np.all(fill(1.0, side) == np.array(EXIT_FILL, np.uint8), axis=-1))
        assert check(ys, xs), side


def test_countdown_starts_at_the_top_and_goes_clockwise():
    out = render(black(), Overlay(countdown=("left", 0.25)), bgr=False)
    ys, xs = np.nonzero(np.all(out == np.array(EXIT_FILL, np.uint8), axis=-1))
    cx, cy = xs.mean(), ys.mean()
    # a quarter from 12 o'clock clockwise is the top-right quadrant of the ring
    ring = render(black(), Overlay(countdown=("left", 1.0)), bgr=False)
    rys, rxs = np.nonzero(np.all(ring == np.array(EXIT_FILL, np.uint8), axis=-1))
    assert cx > rxs.mean() and cy < rys.mean()


def test_scan_line_follows_the_phase():
    for phase in (0.1, 0.25, 0.75, 0.9):
        out = render(black(), Overlay(scanning=phase), bgr=False)
        per_row = np.all(out == np.array(SCAN, np.uint8), axis=-1).sum(axis=1)
        assert abs(int(per_row.argmax()) - phase * (H - 1)) <= 6, phase


def test_scan_line_glows_golden_with_a_trail_above():
    y = int(round(0.3 * (H - 1)))  # above the "Scanning the fridge" banner
    out = render(black(), Overlay(scanning=0.3), bgr=False).astype(int)
    col = out[:, 5]
    assert tuple(col[y]) == SCAN  # the core
    assert col[y - 10].sum() > col[y + 10].sum() > 0  # the trail above outlasts the bloom below
    assert col[y - 40].sum() > 0 and col[y + 40].sum() == 0
    assert col[y - 10][0] >= col[y - 10][1] >= col[y - 10][2]  # warm: red >= green >= blue
    bgr = render(black(), Overlay(scanning=0.3), bgr=True)
    assert tuple(int(v) for v in bgr[y, 0]) == SCAN[::-1]


def test_long_message_wraps():
    short = render(black(), Overlay(message="Nothing to grab"), bgr=False)
    long = render(black(), Overlay(message="Let go of the joystick to drive. " * 8), bgr=False)

    def rows(img):
        r = np.nonzero(img.any(axis=(1, 2)))[0]
        return r.max() - r.min()

    assert rows(long) > 2 * rows(short)


def test_grey_input():
    grey = np.random.default_rng(1).integers(0, 256, (H, W), dtype=np.uint8)
    out = render(grey, Overlay(), bgr=False)
    assert out.shape == (H, W, 3)
    assert np.array_equal(out[..., 0], grey) and np.array_equal(out[..., 2], grey)
    drawn = render(
        grey, Overlay(boxes=(Box((200, 150, 400, 350), "cup", selected=True),)), bgr=True
    )
    assert is_colour(drawn[250, 200], ACCENT[::-1])


def test_unknown_countdown_direction():
    with pytest.raises(ValueError):
        render(black(), Overlay(countdown=("sideways", 0.5)), bgr=False)


def test_row_title():
    assert row_title(0, 2) == "Row 1 of 2"
    assert row_title(2, 3) == "Row 3 of 3"


def test_render_720p_is_fast():
    img = noise(720, 1280)
    ov = Overlay(
        boxes=tuple(Box((60 + 200 * i, 200, 220 + 200 * i, 420), "cup", i == 2) for i in range(6)),
        title=row_title(1, 2),
        hints=("< > item", "^ v row", "hold to exit"),
        message="Let go of the joystick to drive",
        countdown=("down", 0.4),
        scanning=0.5,
        crop=(100, 60, 1180, 668),
    )
    render(img, ov, bgr=True)  # warm up
    n = 10
    t0 = time.perf_counter()
    for _ in range(n):
        render(img, ov, bgr=True)
    assert (time.perf_counter() - t0) / n < 0.020


# ------------------------------------------------------------------ the info frame (hints shown)

HINTS = ("< > item", "^ v row", "hold at an end to exit")
WHITE = (255, 255, 255)


def _band_rows(out):
    """The rows of the bottom info band: from the bottom up while no white source pixel."""
    rows = 0
    for y in range(out.shape[0] - 1, -1, -1):
        if count(out[y : y + 1], WHITE):
            break
        rows += 1
    return rows


@pytest.mark.parametrize("h, w", [(480, 640), (180, 320), (720, 1280)])
def test_the_info_band_is_never_over_the_image(h, w):
    img = np.full((h, w, 3), 255, np.uint8)
    ov = Overlay(title=row_title(0, 3), hints=HINTS, crop=(0, 0, w // 2, h // 2))
    out = render(img, ov, bgr=False)
    assert out.shape == img.shape
    assert _band_rows(out) >= int(0.05 * h)  # the band: no source pixel in it
    assert count(out[0:2], WHITE) == 0  # nor in the title band


def test_every_hint_is_drawn_whole(monkeypatch):
    from fridge_peering_mode import annotate as an

    spans = []
    real = an._Draw.put

    def put(self, text, x, y_base, scale, rgb):
        spans.append((x, x + self.text_size(text, scale)[0], self.w))
        return real(self, text, x, y_base, scale, rgb)

    monkeypatch.setattr(an._Draw, "put", put)
    for h, w in ((180, 320), (720, 1280), (480, 640)):
        spans.clear()
        render(black(h, w), Overlay(hints=HINTS), bgr=False)
        assert spans and all(0 <= a and b <= wd for a, b, wd in spans)


def test_a_box_label_at_the_crop_edge_stays_in_the_image_area():
    img = np.full((H, W, 3), 255, np.uint8)
    ov = Overlay(
        boxes=(Box((0, 0, 100, 120), "cup", selected=True),), hints=HINTS, title=row_title(0, 2)
    )
    out = render(img, ov, bgr=False)
    band = _band_rows(out)
    assert count(out[: H - band], ACCENT) > 0  # the box and its tag drawn
    assert count(out[H - band :], ACCENT) == 0  # nothing of it in the band


def _reddish(img):
    return int(np.sum(np.all(np.abs(img.astype(int) - np.array(EXIT_FILL)) < 40, axis=-1)))


@pytest.mark.parametrize("side", ["left", "right", "up", "down"])
def test_the_exit_countdown_fills_the_info_band_in_every_direction(side):
    def red_in_band(f):
        out = render(black(180, 320), Overlay(hints=HINTS, countdown=(side, f)), bgr=False)
        return _reddish(out[150:])

    a, b, c = red_in_band(0.0), red_in_band(0.4), red_in_band(0.9)
    assert a == 0 < b < c
