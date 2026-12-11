"""A hook that cannot plan refuses fast: the approach's cuRobo plan is abandoned after
open_hook_approach_plan_s (SlowPlan) and nothing more is asked of the planner still finishing it;
a "busy" answer from that plan of ours is waited out, not blamed on another client; and with
open_hook_library_refuse the plan library refuses a handle whose planned neighbours all refused."""

import time

import numpy as np
import pytest
from fridge_hook import open_door, plan_library, planning
from fridge_hook_fake import Plan, fridge  # noqa: F401 -- fridge: the fixture

CANCELLED = "plan_to_pose: no result in 30 s -- goal cancelled"
BUSY = "planner busy — one plan at a time"


def test_a_free_leg_past_its_time_is_abandoned(fridge, monkeypatch):  # noqa: F811
    arm, planner, _ = fridge
    deadlines = []

    def slow(pos, quat, start, hold=0, *, deadline=None):  # cuRobo still planning at the deadline
        deadlines.append(deadline)
        time.sleep(max(0.0, deadline - time.monotonic()) + 0.01)
        return Plan(False, CANCELLED)

    monkeypatch.setattr(arm, "plan_to_pose", slow)
    p, quat = arm.fk.pose(arm.q)
    planner.free_plan_s = 0.2
    t0 = time.monotonic()
    with pytest.raises(planning.SlowPlan, match="no plan in 0.2 s"):
        planner.motion([planning.free(p + [0.1, 0, 0], quat, "line up", [])], arm.q)
    assert time.monotonic() - t0 < 1.0
    assert len(deadlines) == 1 and deadlines[0] == pytest.approx(t0 + 0.2, abs=0.05)
    assert planner.abandoned_until > time.monotonic() + 10


def test_a_free_leg_refused_in_time_is_only_declined(fridge, monkeypatch):  # noqa: F811
    arm, planner, _ = fridge
    monkeypatch.setattr(arm, "plan_to_pose", lambda *a, **k: Plan(False, "MotionGenStatus.IK_FAIL"))
    p, quat = arm.fk.pose(arm.q)
    planner.free_plan_s = 5.0
    motion, why = planner.motion([planning.free(p + [0.1, 0, 0], quat, "line up", [])], arm.q)
    assert motion is None and "IK_FAIL" in why
    assert planner.abandoned_until == 0.0


def test_without_a_limit_the_request_keeps_the_search_deadline(fridge, monkeypatch):  # noqa: F811
    arm, planner, _ = fridge
    seen = []
    plan = arm.plan_to_pose
    monkeypatch.setattr(arm, "plan_to_pose", lambda *a, **k: seen.append(k) or plan(*a, **k))
    p, quat = arm.fk.pose(arm.q)
    planner.motion([planning.free(p + [0.05, 0, 0], quat, "x", [])], arm.q)
    assert len(seen) == 1 and "deadline" not in seen[0]


@pytest.mark.parametrize("abandoned", [True, False])
def test_busy_with_our_abandoned_plan_is_waited_out(fridge, monkeypatch, abandoned):  # noqa: F811
    arm, planner, _ = fridge
    monkeypatch.setattr(planning, "BUSY_WAIT_S", 0.01)
    answers = [Plan(False, BUSY)] * (planning.BUSY_RETRIES + 3)
    plan = arm.plan_to_pose
    monkeypatch.setattr(
        arm, "plan_to_pose", lambda *a, **k: answers.pop(0) if answers else plan(*a, **k)
    )
    if abandoned:
        planner.abandoned_until = time.monotonic() + 5.0
    p, quat = arm.fk.pose(arm.q)
    goal = planning.free(p + [0.05, 0, 0], quat, "x", [])
    if abandoned:
        motion, why = planner.motion([goal], arm.q)
        assert motion is not None, why
    else:
        with pytest.raises(planning.PlannerBusy, match="another client"):
            planner.motion([goal], arm.q)


class _Preflight:
    """_hook_preflight with its geometry and planning stubbed: `hook_from` stands in for
    _hook_from (the approach and the pulls)."""

    def __init__(self, monkeypatch, hook_from, seed=None):
        self.calls = []

        def counted(*args):
            self.calls.append(args)
            return hook_from(*args)

        cand = dict(flip=False, h=np.zeros(3), pos=np.zeros(3), quat=np.array([0, 0, 0, 1.0]))
        monkeypatch.setattr(open_door.F, "GRASP", "front")
        monkeypatch.setattr(open_door, "grasp_candidates", lambda *a: [cand])
        monkeypatch.setattr(open_door, "closed_door", lambda *a: None)
        monkeypatch.setattr(
            open_door, "FridgeModel", lambda door: type("M", (), {"full": lambda s, d: []})()
        )
        monkeypatch.setattr(open_door, "standoffs", lambda c: [0.08])
        monkeypatch.setattr(open_door, "approach_goals", lambda *a: [])
        monkeypatch.setattr(open_door, "_library_hints", lambda *a: ((55.0, 45.0), seed))
        monkeypatch.setattr(open_door, "_hook_from", counted)
        self.planner = type(
            "P",
            (),
            dict(
                search=lambda s: None,
                preflight_start=lambda s, *a: False,
                check_deadline=lambda s: None,
                join=lambda s, *a, **k: None,
            ),
        )()

    def __call__(self, geom):
        return open_door._hook_preflight(self.planner, geom, np.zeros(7), None)


GEOM = dict(h_raw=np.array([0.80, -0.15, 0.368]), n=np.array([-1.0, 0.0, 0.0]))


def _slow(*args):
    raise planning.SlowPlan("line up 8 cm out: cuRobo had no plan in 4 s -- abandoned")


def test_an_abandoned_seeded_approach_is_not_tried_again_unseeded(monkeypatch):
    preflight = _Preflight(monkeypatch, _slow, seed=np.zeros(7))
    assert preflight(GEOM) is None
    assert len(preflight.calls) == 1  # the unseeded approach would only meet cuRobo still busy


def test_an_abandoned_approach_declines_the_hook(monkeypatch):
    preflight = _Preflight(monkeypatch, _slow)
    assert preflight(GEOM) is None and len(preflight.calls) == 1


def _library(ok_at=None):
    """Four planned handles 3 cm round GEOM's at its yaw, all refused but `ok_at` (an index)."""
    h = GEOM["h_raw"]
    spots = [h + d for d in ([0.03, 0, 0], [-0.03, 0, 0], [0, 0.03, 0], [0, -0.03, 0])]
    entries = [
        dict(h=list(s), yaw=0.0, ok=k == ok_at, lag=55.0 if k == ok_at else None)
        for k, s in enumerate(spots)
    ]
    far = dict(h=list(h + [0.12, 0.0, 0.0]), yaw=0.0, ok=True, lag=55.0)
    return plan_library.PlanLibrary(entries + [far], {})


@pytest.mark.parametrize(
    "refuse, ok_at, planned", [(True, None, False), (True, 2, True), (False, None, True)]
)
def test_the_library_refuses_where_every_planned_neighbour_refused(
    monkeypatch, refuse, ok_at, planned
):
    preflight = _Preflight(monkeypatch, lambda *a: None)
    lines = []
    monkeypatch.setattr(open_door, "say", lines.append)
    monkeypatch.setattr(open_door, "PLAN_LIBRARY", _library(ok_at))
    monkeypatch.setattr(open_door, "LIBRARY_REFUSE", refuse)
    preflight(GEOM)
    assert bool(preflight.calls) == planned
    if not planned:
        line = next(t for t in lines if "refused without planning" in t)
        assert "none of the 4 planned handles" in line and "+12 cm out" in line


def test_too_few_planned_neighbours_never_refuse(monkeypatch):
    preflight = _Preflight(monkeypatch, lambda *a: None)
    lib = _library()
    lib.entries = lib.entries[:3]
    lib._key = lib._key[:3]
    monkeypatch.setattr(open_door, "PLAN_LIBRARY", lib)
    monkeypatch.setattr(open_door, "LIBRARY_REFUSE", True)
    preflight(GEOM)
    assert preflight.calls
