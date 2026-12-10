"""The press's touch is believed only in the height band over the cameras' top, the driver's estimate agreeing
(depth_press.TOUCH_BAND_M, DRIVER_AGREES_N, ABOVE_BAND_HOLD_S): 2026-12-10's three false touches, 57-59 mm over the
top with the driver reading nothing, are refused; the real ones at +25..+30, the driver reading 11 N, are not."""

from box_opening.tasks import depth_press as dp

TOP = 0.28


def force(d=None, top=TOP):
    sf = dp.StrokeForce.__new__(dp.StrokeForce)
    sf.stop_n, sf.top_z = 12.0, top
    sf.client = None
    from collections import deque

    sf.kept = deque()
    sf.reset()
    sf._last_d = d
    return sf


def test_a_touch_in_the_band_is_believed_where_the_driver_agrees_or_gives_nothing():
    sf = force(d=11.0)
    sf.agree_since = 1.0
    assert sf.believes(1.0, TOP + 0.030)
    assert force(d=None).believes(1.0, TOP + 0.030)  # no driver estimate: the springs alone, as before


def test_a_touch_in_the_band_the_driver_does_not_feel_is_not_believed():
    assert not force(d=-0.9).believes(1.0, TOP + 0.030)


def test_tonights_false_touches_above_the_band_are_refused():
    for above, d in ((0.0569, -0.5), (0.0583, None), (0.0578, -0.9), (0.0591, -1.3)):
        assert not force(d=d).believes(1.0, TOP + above)


def test_something_real_above_the_band_is_believed_once_the_driver_has_felt_it_long_enough():
    sf = force(d=8.0)
    sf.agree_since = 1.0
    assert not sf.believes(1.0 + dp.ABOVE_BAND_HOLD_S / 2, TOP + 0.060)
    assert sf.believes(1.0 + dp.ABOVE_BAND_HOLD_S, TOP + 0.060)


def test_a_rise_in_the_band_is_always_the_button_and_above_it_only_where_believed():
    sf = force(d=0.5)
    assert sf.believes_rise(1.0, TOP + 0.030)  # met before the force builds
    assert not sf.believes_rise(1.0, TOP + 0.058)


def test_no_top_known_believes_everything_as_before():
    assert force(d=-1.0, top=None).believes(1.0, 0.5)
