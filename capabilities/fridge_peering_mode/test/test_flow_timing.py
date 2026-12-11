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
OVER_60 = {}
# the nominal can's phases over target x SLACK: what binds each
OVER_PHASE = {
    "Base SHARED + scene capture": "the front's SAM 3 (2.9 s) before the look-at moves",
    "Look-at move || scene SAM 3": "setup, ranking and cuRobo (1.35 s) before the move (1.43 s at "
    "lookat_joint_speed_rad_s 0.6); the overlap with the front is Alex's call",
    "Settle + wrist SAM 3 + items": "SAM 3's 2.2 s and the items' 0.9 s, measured",
    "Grab press -> motion": "the route's wait (0.47) and the blend's check of its first "
    "50 points (0.14)",
    "Carry home + release": "the joints' 0.65 rad/s bind 44% and the tool's 0.20 m/s 39% of "
    "the 6.8 s path; the plan wait and the hand-back",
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


@pytest.mark.parametrize(
    "name, used, looks, moves, human",
    [
        ("recovery: can 7 cm off, auto-retarget", ["look"], 1, 0, ["selection"]),
        ("recovery: can not seen, better view, grab", ["look", "view"], 2, 1, ["selection"]),
        ("recovery: closed on nothing, re-grasp", ["look", "regrasp"], 1, 0, ["selection"]),
        ("recovery: two cans, pick on screen", ["look", "pick"], 1, 0,
         ["selection", "pick on screen"]),
    ],
)  # fmt: skip
def test_each_recovery_scenario_takes_its_branch_by_itself(results, name, used, looks, moves,
                                                           human):  # fmt: skip
    r = results[name]
    got = r["pipeline"]["recovery"]
    assert (got["used"], got["looks"], got["moves"]) == (used, looks, moves), got
    assert [w for _, _, w in r["human"]] == human
    assert r["grasp_calls"] == 2


def test_not_seen_from_either_view_holds_and_backs_out_to_the_shelf_view(results):
    r = results["recovery: not seen from the view, Back out to the shelf view, Grab"]
    assert [w for _, _, w in r["human"]] == ["selection", "recovery choice", "selection"]
    names = [s["name"] for s in r["spans"] if s["lane"] == "main"]
    for step in ("recovery: wrist look", "recovery: to the back", "recovery: back from the back",
                 "grab: back along the move out (Back out)"):  # fmt: skip
        assert any(n.startswith(step) for n in names), names


def test_the_sensitivity_rows_run_and_none_is_faster_than_the_nominal():
    """reviewer-9's under-counted costs: reported (flow_timing.main), not a budget."""
    got = ft.sensitivity(scenarios=[ft.SCENARIOS[0]])["can"]
    assert set(got) == {"nominal", *ft.SENSITIVITY, "worst case"}
    assert all(v >= got["nominal"] - 1e-6 for v in got.values())
    assert got["non-home start +7.6 s"] == pytest.approx(got["nominal"] + 7.6, abs=0.2)


def test_the_route_cache_paused_at_the_press_spares_the_warm_its_contention():
    scn = ft.SCENARIOS[0]
    paused = ft.run(scn, opts={"contention": 1.5})["machine_s"]
    running = ft.run(scn, opts={"contention": 1.5, "cache_pause": False})["machine_s"]
    assert paused == pytest.approx(ft.run(scn)["machine_s"]) and running > paused + 0.5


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
