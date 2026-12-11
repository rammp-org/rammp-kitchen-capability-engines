"""The grip watch and the door-angle evidence (pull_checks.py), on the numbers of the 2026-11-30 chair session."""

import numpy as np
import pytest

from fridge_hook import pull_checks as C


def watch(readings, closure, **kwargs):
    values = iter(readings)
    w = C.GripWatch(lambda: next(values), closure, period_s=0.0, **kwargs)
    return w, [w() for _ in readings]


def test_front_grasp_that_held_is_held():
    w, stops = watch([0.566 / 0.8] * 40, 0.566 / 0.8, stop=True)  # open-002: the finger joint constant at 0.566 rad
    assert w.held and not any(stops)


def test_side_grasp_that_slipped_is_lost_and_stops():
    # open-001: finger 0.632 -> 0.786 rad about 3 s into the pull
    w, stops = watch([0.79, 0.79, 0.80, 0.90, 0.98, 0.98], 0.79, stop=True, angle=lambda: -12.0)
    assert stops == [False, False, False, False, False, True]
    assert not w.held and w.lost == {"closure": 0.98, "door_deg": -12.0}
    assert "GRIP LOST with the door about 12 deg open" in w.words()


def test_report_mode_records_the_loss_without_stopping():
    w, stops = watch([0.79, 0.98, 0.98, 0.98], 0.79)
    assert not any(stops) and w.lost is not None


def test_one_bad_sample_or_a_missed_one_is_not_a_loss():
    def read():
        value = next(values)
        if value is None:
            raise RuntimeError("stale")
        return value

    values = iter([0.72, 0.99, 0.72, None, float("nan"), 0.72])
    w = C.GripWatch(read, 0.72, stop=True, period_s=0.0)
    assert not any(w() for _ in range(6)) and w.held


def test_hook_bar_turning_in_the_jaws_is_held_and_the_empty_position_is_lost():
    w, _ = watch([0.728, 0.71, 0.70, 0.699], 0.728, stop=True, empty=0.82)  # WS11-MON4's ten held hook pulls
    assert w.held
    w, stops = watch([0.76, 0.80, 0.815, 0.82, 0.82], 0.76, stop=True, empty=0.82)  # inside the margin, but empty
    assert stops[-1] and w.lost["closure"] == 0.82


def test_dropouts_to_zero_neither_lose_the_grip_nor_spoil_the_reference():
    w, stops = watch([0.72, 0.72, 0.0, 0.72, 0.0, 0.72], 0.0, stop=True)  # the grasp reading itself a dropout
    assert w.closure == 0.72 and w.held and not any(stops)
    w, stops = watch([0.72, 0.72, 0.0, 0.95, 0.95, 0.95], 0.72, stop=True)
    assert stops[-1]
    # 12-08 firm pull: one dropout seen by the first two polls (the driver's 20 Hz reading, polled at 50 Hz)
    w, stops = watch([0.0, 0.0, 0.694, 0.694, 0.694, 0.694], 0.694, stop=True)
    assert w.closure == 0.694 and w.held and not any(stops)


def test_hand_force_is_reported_with_its_rest_value():
    forces = iter([4.0, 30.8, 6.0])
    w = C.GripWatch(lambda: 0.72, 0.72, force=lambda: next(forces), angle=lambda: 1.5, period_s=0.0)
    [w() for _ in range(3)]
    report = w.report()
    assert (report["hand_force_rest_n"], report["hand_force_peak_n"]) == (4.0, 30.8)


def test_unwatched_pull_is_not_called_held():
    assert not C.GripWatch(lambda: 0.72, 0.72).held


HELD = {"held": True}
LOST = {"held": False}


@pytest.mark.parametrize(
    ("pull", "target", "grip", "pushed", "verdict", "least"),
    [
        (45.0, 45.0, HELD, 93.0, "pull_only", 45.0),  # open-002..004: the push is planned, not measured
        (40.0, 40.0, LOST, 90.0, "unverified", None),  # open-001: reported OPEN OK with the door shut
        (45.0, 45.0, None, 90.0, "unverified", None),
        (45.0, 45.0, HELD, None, "short", 45.0),  # the push stopped
        (30.0, 45.0, HELD, None, "short", 30.0),
        (93.5, 94.0, HELD, None, "ok", 93.5),  # the hook: the hand on the bar at the end
        (70.0, 94.0, HELD, None, "short", 70.0),
    ],
)
def test_door_evidence(pull, target, grip, pushed, verdict, least):
    found = C.door_evidence(90.0, pull, target, grip, pushed_to_deg=pushed)
    assert (found["verdict"], found["door_deg_min"]) == (verdict, least)


def test_arc_check_compares_the_radius_with_the_door_model():
    fit = (np.zeros(2), 0.372, 0.0013, 44.0)  # open-003: 0.098 into / 0.371 along
    assert C.arc_check(fit, 0.377)["consistent"]
    assert not C.arc_check((np.zeros(2), 0.30, 0.001, 44.0), 0.377)["consistent"]
    assert C.arc_check(None, 0.377) == {"fitted": False}


def test_modes_are_checked():
    assert C.mode("stop", "open_grip_check") == "stop"
    with pytest.raises(ValueError, match="open_grip_check"):
        C.mode("on", "open_grip_check")


def test_a_loosening_late_in_the_hook_pull_neither_stops_it_nor_counts_as_lost():
    angles = iter([40.0, 60.0, 72.0, 80.0, 84.0, 88.0, 90.0])
    w, stops = watch(
        [0.69, 0.69, 0.69, 0.69, 0.80, 0.98, 0.98],
        0.69,
        stop=True,
        empty=1.0,
        angle=lambda: next(angles, 90.0),
        quiet_from_deg=70.0,
    )
    assert not any(stops) and w.lost is None and w.held
    assert w.quiet_at == 72.0 and w.ignores_end()
    assert w.late is not None and w.late["closure"] == pytest.approx(0.98)
    assert "checked to 72 deg; the jaws loosened" in w.words() and "not counted" in w.words()
    assert w.report()["unchecked_from_deg"] == 72.0 and "loosened_unchecked" in w.report()


def test_a_loss_before_the_hook_pull_is_most_of_the_way_still_stops_it():
    w, stops = watch(
        [0.69, 0.69, 0.80, 0.98, 0.98], 0.69, stop=True, empty=1.0, angle=lambda: 40.0, quiet_from_deg=70.0
    )
    assert stops[-1] and w.lost is not None and w.quiet_at is None and not w.ignores_end()
    assert "GRIP LOST with the door about 40 deg open" in w.words()


def test_a_grip_held_past_the_angle_says_how_far_it_was_checked():
    w, stops = watch([0.69] * 6, 0.69, stop=True, angle=lambda: 75.0, quiet_from_deg=70.0)
    assert not any(stops) and w.held and w.late is None
    assert w.words().endswith("(checked to 75 deg)")
