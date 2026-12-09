"""A look flies in POSITION control, whatever the run's own mode (constants.LOOK_SPEED; core.as_look): the hand
where its reference is, at the free-air lines' cruise on the position profile (owner 2026-12-04, all speed-ups).
From 2026-11-16 it flew slow and eased softly under the run's own gains (owner, of the wrist look: "we need to
make the arm look more docile here because it looks snappy and scary"): the snap was the joint impedance's lag
caught up at the end of a turn whose reference was over in 0.75 s."""

import numpy as np
import pytest
from conftest import Q0, Q1, FakeClient
from conftest import leg as make_leg
from conftest import runner as make_runner

from box_opening.constants import (
    COMPLIANT_FREE_LINE_SPEED,
    JOINT_VMAX,
    LOOK_SPEED,
    TRANSIT_SPEED,
)
from box_opening.primitives.core import as_look
from box_opening.runtime.retime import RetimeParams, positions_to_traj, retime_group

NAMES = ["joint_%d" % i for i in range(1, 8)]


def _wrist_turn(rad=0.6, n=40):
    """The wrist look's kind of leg: joints 5-7 turn `rad` where the arm rests, the arm above them still."""
    end = list(Q0)
    for j in (4, 5, 6):
        end[j] += rad
    pts = [list(np.asarray(Q0) + (np.asarray(end) - np.asarray(Q0)) * k / n) for k in range(n + 1)]
    return positions_to_traj(NAMES, pts)


def _flown(traj, speed, params):
    """(duration s, peak joint speed rad/s) of `traj` re-timed."""
    out, info = retime_group([traj], [speed], JOINT_VMAX, params)
    t = np.array([p.time_from_start.sec + p.time_from_start.nanosec / 1e9 for p in out.points])
    q = np.array([p.positions for p in out.points])
    v = np.abs(np.diff(q, axis=0) / np.diff(t)[:, None]).max(axis=1)
    return info["duration_s"], float(v.max())


@pytest.fixture(autouse=True)
def _air_in_position(request, monkeypatch):
    """These are the looks of air_control "position" (constants.AIR_CONTROL_ENV); the test of "impedance" sets it."""
    from box_opening.constants import AIR_CONTROL_ENV

    monkeypatch.setenv(AIR_CONTROL_ENV, "position")


def test_with_air_control_impedance_a_look_flies_as_it_flew_slow_in_the_runs_own_mode(monkeypatch):
    """Review of #139 (2026-12-08): the faster look in position is air_control "position"'s. With "impedance"
    (the default, a deployment that keeps every leg as flown) a look is as it flew to 2026-12-04: a quarter of
    the joint limits, eased 0.8 / 0.6, in the run's own mode under its own gains."""
    from box_opening.constants import AIR_CONTROL_ENV, LOOK_FLOWN_ACCEL, LOOK_FLOWN_DECEL, LOOK_FLOWN_SPEED

    monkeypatch.setenv(AIR_CONTROL_ENV, "impedance")
    leg = make_leg("survey:angle-1", start=Q0, end=Q0, speed=TRANSIT_SPEED)
    was = (leg.compliant, leg.gains)
    look = as_look(leg)
    assert (look.speed, look.ease) == (LOOK_FLOWN_SPEED, (LOOK_FLOWN_ACCEL, LOOK_FLOWN_DECEL)) == (0.25, (0.8, 0.6))
    assert (look.compliant, look.gains) == was


def test_a_look_flies_in_position_at_the_free_air_lines_cruise_on_the_position_profile():
    look = as_look(make_leg("survey:angle-1", start=Q0, end=Q0, speed=TRANSIT_SPEED))
    assert (look.speed, look.compliant, look.gains, look.ease) == (LOOK_SPEED, False, None, None)
    assert LOOK_SPEED == COMPLIANT_FREE_LINE_SPEED < TRANSIT_SPEED


def test_the_runner_retimes_and_flies_a_look_in_position_whatever_the_runs_mode(tmp_path):
    """The position profile (no wrist ceiling, eased at 6 / 3) in a compliant run as in a position one; flown
    in position, the arm waited still first only after a goal in the joint impedance."""
    for compliant in (True, False):
        client = FakeClient()
        client.compliant = compliant
        runner = make_runner(client, tmp_path)
        assert runner.retime_params(as_look(make_leg("survey:angle-1", start=Q0, end=Q1))) == RetimeParams()
        modes, real = [], client.execute

        def execute(*a, _real=real, _client=client, _modes=modes, **k):
            _modes.append(bool(getattr(_client, "compliant", False)))
            return _real(*a, **k)

        client.execute = execute
        legs = [make_leg("before", start=Q0, end=Q1), as_look(make_leg("survey:angle-1", start=Q1, end=Q0))]
        assert [r.ok for r in runner.run(legs, execute=True)] == [True, True]
        assert modes == [compliant, False] and client.compliant is compliant
        assert client.stills == ([1] if compliant else [])


def test_a_wrist_turn_flown_as_a_look_takes_a_third_of_the_time_and_no_less_than_the_turn_that_snapped(tmp_path):
    """The same 0.6 rad turn of the wrist as a look flew it from 2026-11-16 (0.25 of each joint's limit, eased
    at 0.8 / 0.6 rad/s^2: 2.9 s) and as it flies now: well under half the time, no joint over the free-air
    lines' cap, and still longer than the 0.75 s of the reference the hand snapped after on 2026-11-12."""
    client = FakeClient()
    client.compliant = True
    runner = make_runner(client, tmp_path)
    traj = _wrist_turn()
    was_s, was_peak = _flown(traj, 0.25, RetimeParams(accel=0.8, decel=0.6))
    look = as_look(make_leg("survey:angle-1", start=Q0, end=Q0))
    now_s, now_peak = _flown(traj, look.speed, runner.retime_params(look))
    assert was_s == pytest.approx(2.9, abs=0.05) and was_peak < 0.30
    assert now_peak <= LOOK_SPEED * 0.9 * 1.222 + 0.01
    assert 0.75 < now_s <= 0.45 * was_s


def test_the_wrist_looks_views_fly_as_looks(ctx, tmp_path, monkeypatch):
    """survey.fly_view: every view the wrist looks from, the front's and the side survey's alike."""
    from types import SimpleNamespace

    from box_opening.tasks import survey as sv

    client = ctx.client
    runner = make_runner(client, tmp_path)
    flown = []
    monkeypatch.setattr(runner, "run", lambda legs, execute=False: flown.extend(legs) or [SimpleNamespace(ok=True)])
    band = SimpleNamespace(path_refusal=lambda traj: None)
    view = SimpleNamespace(name="survey:angle-1", joints=list(Q1))  # away from where the arm stands (Q0)
    assert sv.fly_view(ctx, runner, view, band, True) == ("flown", None)
    (leg,) = flown
    assert (leg.speed, leg.compliant, leg.ease) == (LOOK_SPEED, False, None) and leg.gains is None
