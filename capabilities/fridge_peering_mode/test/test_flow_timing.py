"""The shelf-view grab's time budget (tools/flow_timing.py): every scenario, run through the real
shelf view, pipeline and strategies on a virtual clock with the robot's measured latencies (the
Jetson under load), finishes in under BUDGET_S of machine time (the user's choices excluded), and
no phase takes longer than its budget in PHASE_BUDGET_S."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import flow_timing as ft  # noqa: E402

SLACK = 1.3  # a phase's budget: the reviewer's target (flow_timing.REVIEW_PHASES) x this
# over the budget now, each with what is left to cut (strict: a cut that brings one under fails
# here until it is taken off the list). Totals, machine s (pessimistic CPU):
OVER_60 = {
    "cup (blue handle)": "64.8: the cup's grasp 29 s (its handle look, IK and cuRobo 8.6 from "
    "run 6's old flow), the carry 11.1 at the tool's 0.10 m/s",
    "can: refused, Back out, Grab": "65.0: the move out twice (9.3 each) and back along it (7.8)",
    "can: failed after the push, Retry": "62.4: the failed push reversed at "
    "approach_exit_speed_mps (9.7 s)",
}
# the nominal can's phases over target x SLACK: what binds each
OVER_PHASE = {
    "Base SHARED + scene capture": "the front's SAM 3 (2.9 s) before the look-at moves",
    "Look-at move || scene SAM 3": "the look-at's move (4.4 s) after the front, not during it",
    "Settle + wrist SAM 3 + items": "SAM 3's 2.2 s and the items' 0.9 s, measured",
    "Grab press -> motion": "the twitch back to the route's start (0.4) and the route's wait",
    "Grasp": "#142's push 4.5 s and the cuRobo plan to the pre-grasp",
    "Carry home + release": "CARRY_SPEED_MPS 0.10 binds: 11.9 s of ~1.1 m",
}


@pytest.fixture(scope="module")
def results():
    return {s.name: ft.run(s, "pessimistic") for s in ft.SCENARIOS}


@pytest.mark.parametrize("name", [s.name for s in ft.SCENARIOS])
def test_the_run_ends_with_the_item_held(results, name):
    r = results[name]
    assert r["ended"] == "grab" and r["why"] == "grab", r["log"][-5:]


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(s.name, marks=pytest.mark.xfail(strict=True, reason=OVER_60[s.name]))
        if s.name in OVER_60
        else s.name
        for s in ft.SCENARIOS
    ],
)
def test_machine_time_is_under_the_budget(results, name):
    r = results[name]
    assert r["machine_s"] <= ft.BUDGET_S, ft.table(r)


@pytest.mark.parametrize(
    "phase,target",
    [
        pytest.param(n, t, marks=pytest.mark.xfail(strict=True, reason=OVER_PHASE[n]))
        if n in OVER_PHASE
        else (n, t)
        for n, t, _ in ft.REVIEW_PHASES
    ],
)
def test_the_nominal_cans_phases_are_within_the_reviewers_targets(results, phase, target):
    got = ft.review_phases(results["can"])
    assert got[phase] <= target * SLACK + 1e-6, got


def test_human_time_is_the_selection_and_the_choices_only(results):
    r = results["can: refused, Retry"]
    assert [w for _, _, w in r["human"]] == ["selection", "recovery choice"]
    assert r["human_s"] == pytest.approx(5.0 + 2.0, abs=0.2)


def test_a_thread_runs_on_its_own_copy_of_the_clock():
    clock, tl = ft.Clock(), ft.Timeline()
    ft.CLOCK, ft.TL = clock, tl
    try:
        th = ft.VThread(target=lambda: clock.advance(2.0), name="w")
        clock.advance(1.0)
        th.start()
        assert clock.now() == 1.0 and th.is_alive()
        th.join(0.5)
        assert clock.now() == 1.5 and th.is_alive()
        th.join()
        assert clock.now() == 3.0 and not th.is_alive()
    finally:
        ft.CLOCK = ft.TL = None


def test_the_can_geometry_is_142s():
    grasp = pytest.importorskip("grab_container.grasp")
    if not hasattr(grasp, "can_targets"):
        pytest.skip("this grab_container has no can grab (#142 e3ad20f)")
    g = ft.GraspGeometry()
    for yaw in (0.0, 12.0, -20.0):
        ours, theirs = g.can_targets([1.0, 0.0, 0.3], yaw), grasp.can_targets([1.0, 0.0, 0.3], yaw)
        for a, b in zip(ours, theirs, strict=True):
            assert np.allclose(a, b)


def test_every_latency_says_where_it_comes_from():
    for name, lat in ft.LATENCY.items():
        assert lat.kind in ("measured", "computed", "assumed"), name
        assert lat.source, name
