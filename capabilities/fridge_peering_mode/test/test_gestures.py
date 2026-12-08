"""gestures.py: shelf view's joystick (flick, exit hold, centred), offline. From the repo root:

uv run --no-project --with numpy --with pytest python3 -m pytest -q \
    capabilities/fridge_peering_mode/test/test_gestures.py
"""

import pytest
from fridge_peering_mode.gestures import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Centred,
    Event,
    GestureParams,
    StickInput,
    direction,
)


def always(d):
    return True


def never(d):
    return False


def feed(stick, samples, can_step=always, t0=0.0, hz=30):
    """Feed `samples` at the HMI's 30 Hz from t0; the events, None where there was none."""
    return [stick.update(s, t0 + i / hz, can_step) for i, s in enumerate(samples)]


def events(out):
    return [e for e in out if e is not None]


# direction


def test_direction_each_axis():
    assert direction(0.6, 0.0, 0.5) == RIGHT
    assert direction(-0.6, 0.0, 0.5) == LEFT
    assert direction(0.0, 0.6, 0.5) == UP
    assert direction(0.0, -0.6, 0.5) == DOWN


def test_direction_threshold_is_inclusive():
    assert direction(0.5, 0.0, 0.5) == RIGHT
    assert direction(0.49, 0.0, 0.5) is None
    assert direction(0.0, 0.0, 0.5) is None


def test_direction_dominant_axis():
    assert direction(0.6, 0.3, 0.5) == RIGHT
    assert direction(-0.3, -0.6, 0.5) == DOWN
    # the dominant axis must itself reach the threshold
    assert direction(0.45, 0.4, 0.5) is None


def test_direction_tie_goes_to_y():
    assert direction(0.6, 0.6, 0.5) == UP
    assert direction(0.6, -0.6, 0.5) == DOWN
    assert direction(-0.6, 0.6, 0.5) == UP


def test_direction_diagonal_on_the_circular_gate():
    # full diagonal on a circular gate is ~0.71 on each axis: the larger one wins
    assert direction(0.70, 0.71, 0.5) == UP
    assert direction(0.71, 0.70, 0.5) == RIGHT
    assert direction(-0.71, -0.70, 0.5) == LEFT


# StickInput: flick


def test_fires_on_the_push_not_the_release():
    stick = StickInput()
    out = feed(stick, [(0.0, 0.0), (0.3, 0.0), (0.5, 0.0), (0.8, 0.0), (0.3, 0.0), (0.0, 0.0)])
    assert out == [None, None, Event("step", RIGHT), None, None, None]


def test_below_fire_does_not_fire():
    stick = StickInput()
    assert events(feed(stick, [(0.0, 0.0), (0.49, 0.0), (0.0, -0.49), (0.0, 0.0)])) == []


def test_no_auto_repeat_while_held():
    stick = StickInput()
    out = feed(stick, [(0.0, 0.0)] + [(0.0, 1.0)] * 300)  # 10 s at full up
    assert events(out) == [Event("step", UP)]
    assert not stick.armed


def test_rearm_needs_under_rearm():
    stick = StickInput()
    feed(stick, [(0.0, 0.0), (0.9, 0.0)])
    assert not stick.armed
    # back to 0.3 is not enough: a second push does not fire
    assert events(feed(stick, [(0.3, 0.0), (0.9, 0.0)], t0=1.0)) == []
    assert not stick.armed
    # under 0.2 re-arms, then the next push fires
    out = feed(stick, [(0.19, 0.0), (0.9, 0.0)], t0=2.0)
    assert out == [None, Event("step", RIGHT)]


def test_rearm_is_on_the_larger_axis():
    stick = StickInput()
    feed(stick, [(0.0, 0.0), (0.9, 0.0)])
    stick.update((0.1, 0.25), 1.0, always)
    assert not stick.armed
    stick.update((0.1, 0.15), 1.1, always)
    assert stick.armed


def test_hysteresis_between_rearm_and_fire():
    # wobbling between 0.2 and 0.5 after a fire does nothing; nor before it
    stick = StickInput()
    wobble = [(0.25, 0.0), (0.45, 0.0), (0.21, 0.0), (0.49, 0.0)] * 10
    assert events(feed(stick, [(0.0, 0.0), (0.6, 0.0)] + wobble + [(0.9, 0.0)])) == [
        Event("step", RIGHT)
    ]
    assert events(feed(StickInput(), wobble)) == []


def test_starts_armed_and_each_direction_steps():
    for sample, d in (((-0.7, 0.0), LEFT), ((0.7, 0.0), RIGHT), ((0, 0.7), UP), ((0, -0.7), DOWN)):
        stick = StickInput()
        assert stick.armed
        assert stick.update(sample, 0.0, always) == Event("step", d)


def test_diagonal_flick_steps_on_the_larger_axis():
    stick = StickInput()
    assert events(feed(stick, [(0.0, 0.0), (0.70, 0.71)])) == [Event("step", UP)]
    stick = StickInput()
    assert events(feed(stick, [(0.0, 0.0), (0.6, 0.6)])) == [Event("step", UP)]


def test_flick_asks_can_step_with_the_direction():
    asked = []

    def can_step(d):
        asked.append(d)
        return True

    stick = StickInput()
    stick.update((0.0, -0.8), 0.0, can_step)
    stick.update((0.0, -0.8), 0.1, can_step)
    assert asked == [DOWN]


# StickInput: exit countdown


def test_edge_starts_a_countdown_and_exits_at_exactly_exit_hold():
    stick = StickInput()
    assert stick.update((-0.8, 0.0), 10.0, never) is None
    assert stick.countdown(10.0) == (LEFT, 0.0)
    assert stick.update((-0.8, 0.0), 10.75, never) is None
    assert stick.countdown(10.75) == (LEFT, pytest.approx(0.5))
    assert stick.update((-0.8, 0.0), 11.49, never) is None
    assert stick.update((-0.8, 0.0), 11.5, never) == Event("exit", LEFT)
    assert stick.countdown(11.5) is None


def test_exit_fires_once():
    stick = StickInput()
    out = feed(stick, [(0.0, 1.0)] * 120, can_step=never)  # 4 s held up past the top row
    assert events(out) == [Event("exit", UP)]
    assert out.index(Event("exit", UP)) == 45  # 1.5 s at 30 Hz


def test_countdown_continues_while_over_rearm_toward_its_direction():
    # sagging from 0.8 to 0.3 keeps it going (over rearm, same direction)
    stick = StickInput()
    stick.update((0.8, 0.0), 0.0, never)
    stick.update((0.3, 0.0), 0.7, never)
    stick.update((0.25, 0.1), 1.2, never)
    assert stick.countdown(1.2)[0] == RIGHT
    assert stick.update((0.3, 0.0), 1.5, never) == Event("exit", RIGHT)


def test_countdown_cancelled_by_letting_go():
    stick = StickInput()
    stick.update((0.8, 0.0), 0.0, never)
    stick.update((0.15, 0.0), 1.0, never)
    assert stick.countdown(1.0) is None
    assert stick.armed
    assert stick.update((0.0, 0.0), 1.5, never) is None


def test_countdown_cancelled_by_another_direction():
    stick = StickInput()
    stick.update((0.8, 0.0), 0.0, never)
    # swinging round to up cancels it, and does not step (not re-armed)
    assert stick.update((0.3, 0.8), 1.0, always) is None
    assert stick.countdown(1.0) is None
    assert stick.update((0.8, 0.0), 1.5, never) is None
    assert stick.countdown(1.5) is None


def test_countdown_cancelled_by_none():
    stick = StickInput()
    stick.update((0.8, 0.0), 0.0, never)
    assert stick.update(None, 1.0, never) is None
    assert stick.countdown(1.0) is None
    # still held after the dropout: no new countdown, no exit
    assert stick.update((0.8, 0.0), 1.1, never) is None
    assert stick.update((0.8, 0.0), 3.0, never) is None
    assert stick.countdown(3.0) is None


def test_countdown_restarts_from_zero_after_a_cancel():
    stick = StickInput()
    stick.update((0.8, 0.0), 0.0, never)
    stick.update((0.0, 0.0), 1.4, never)
    stick.update((0.8, 0.0), 2.0, never)
    assert stick.update((0.8, 0.0), 3.4, never) is None
    assert stick.update((0.8, 0.0), 3.5, never) == Event("exit", RIGHT)


def test_countdown_fraction_is_clamped():
    stick = StickInput()
    assert stick.countdown(0.0) is None
    stick.update((0.0, -0.8), 5.0, never)
    assert stick.countdown(4.0) == (DOWN, 0.0)
    assert stick.countdown(20.0) == (DOWN, 1.0)


# StickInput: dropouts and disarm


def test_none_does_not_rearm():
    stick = StickInput()
    feed(stick, [(0.0, 0.0), (0.9, 0.0)])
    assert stick.update(None, 1.0, always) is None
    assert not stick.armed
    assert stick.update((0.9, 0.0), 1.1, always) is None


def test_none_gives_no_event_when_armed():
    stick = StickInput()
    assert stick.update(None, 0.0, always) is None
    assert stick.armed


def test_disarm_suppresses_a_held_stick_until_it_returns_under_rearm():
    stick = StickInput()
    assert stick.update((0.0, 0.9), 0.0, always) == Event("step", UP)
    # the row move: the caller disarms; the user keeps holding up through the move and after
    stick.disarm()
    assert events(feed(stick, [(0.0, 0.9)] * 60 + [(0.0, 0.35)], t0=0.1)) == []
    out = feed(stick, [(0.0, 0.1), (0.0, 0.9)], t0=3.0)
    assert out == [None, Event("step", UP)]


def test_disarm_of_an_armed_stick():
    stick = StickInput()
    stick.disarm()
    assert not stick.armed
    assert stick.update((0.9, 0.0), 0.0, always) is None


def test_disarm_cancels_a_running_countdown():
    stick = StickInput()
    stick.update((0.8, 0.0), 0.0, never)
    stick.disarm()
    assert stick.countdown(0.5) is None
    assert stick.update((0.8, 0.0), 2.0, never) is None


def test_thresholds_are_params():
    p = GestureParams(fire=0.8, rearm=0.4, exit_hold_s=0.5)
    stick = StickInput(p)
    assert stick.update((0.7, 0.0), 0.0, always) is None
    assert stick.update((0.8, 0.0), 0.1, always) == Event("step", RIGHT)
    assert stick.update((0.35, 0.0), 0.2, always) is None
    assert stick.armed
    stick.update((0.9, 0.0), 0.3, never)
    assert stick.update((0.9, 0.0), 0.8, never) == Event("exit", RIGHT)


# Centred


def test_centred_needs_centred_s_continuously():
    c = Centred()
    assert c.update((0.0, 0.0), 0.0) is False
    assert c.fraction(0.25) == pytest.approx(0.5)
    assert c.update((0.01, 0.0), 0.49) is False
    assert c.update((0.0, 0.01), 0.5) is True
    assert c.fraction(0.5) == 1.0
    assert c.update((0.0, 0.0), 2.0) is True


def test_centred_reset_by_a_push():
    c = Centred()
    c.update((0.0, 0.0), 0.0)
    c.update((0.0, 0.0), 0.4)
    assert c.update((0.3, 0.0), 0.45) is False
    assert c.fraction(0.45) == 0.0
    assert c.update((0.0, 0.0), 0.5) is False
    assert c.update((0.0, 0.0), 0.99) is False
    assert c.update((0.0, 0.0), 1.0) is True


def test_centred_reset_by_none():
    c = Centred()
    c.update((0.0, 0.0), 0.0)
    assert c.update(None, 0.4) is False
    assert c.fraction(0.4) == 0.0
    c.update((0.0, 0.0), 0.5)
    assert c.update((0.0, 0.0), 0.9) is False
    assert c.update((0.0, 0.0), 1.0) is True


def test_centred_max_is_radial_and_inclusive():
    c = Centred()
    c.update((0.05, 0.0), 0.0)
    assert c.update((0.0, -0.05), 0.5) is True
    # 0.04 on each axis is 0.057 radially: off centre
    c = Centred()
    c.update((0.0, 0.0), 0.0)
    assert c.update((0.04, 0.04), 0.5) is False
    assert c.update((0.051, 0.0), 0.6) is False


def test_centred_reset():
    c = Centred()
    c.update((0.0, 0.0), 0.0)
    c.update((0.0, 0.0), 0.6)
    c.reset()
    assert c.fraction(0.6) == 0.0
    assert c.update((0.0, 0.0), 0.7) is False
    assert c.update((0.0, 0.0), 1.2) is True


def test_centred_fraction_before_any_sample():
    assert Centred().fraction(10.0) == 0.0


# GestureParams


def test_default_params_are_the_spec():
    assert GestureParams() == GestureParams(
        fire=0.5, rearm=0.2, exit_hold_s=1.5, centred_max=0.05, centred_s=0.5
    )
    assert GestureParams().problems() == []


@pytest.mark.parametrize(
    "kwargs, word",
    [
        ({"rearm": 0.0}, "rearm"),
        ({"rearm": 0.5}, "rearm"),
        ({"rearm": 0.6}, "rearm"),
        ({"fire": 1.2}, "fire"),
        ({"exit_hold_s": 0.0}, "exit_hold_s"),
        ({"centred_max": -0.01}, "centred_max"),
        ({"centred_max": 0.2}, "centred_max"),
        ({"centred_s": 0.0}, "centred_s"),
    ],
)
def test_params_problems(kwargs, word):
    probs = GestureParams(**kwargs).problems()
    assert probs and any(word in p for p in probs)


def test_params_boundaries_ok():
    assert GestureParams(fire=1.0, centred_max=0.0).problems() == []


def test_params_are_frozen():
    with pytest.raises(AttributeError):
        GestureParams().fire = 0.9
