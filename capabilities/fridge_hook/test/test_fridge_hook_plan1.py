"""WS11-PLAN1's options on the push's planning (push_open: open_push_first, open_release_replan,
open_plan_during_pull), offline: the functions loaded through `ast`, with stand-ins for the planner."""

import ast
import copy
import threading
import types
from contextvars import copy_context
from pathlib import Path

import numpy as np
import pytest

PUSH_OPEN = Path(__file__).resolve().parents[1] / "fridge_hook" / "push_open.py"
NAMES = {"configure_planning", "plan_finished_push", "after_release", "PullAhead"}
SETTINGS = {"PUSH_FIRST", "RELEASE_REPLAN", "PLAN_DURING_PULL", "RELEASE_REPLAN_MODES", "RELEASE_REUSE_M"}
SETTINGS |= {"RELEASE_REUSE_MAX_M", "PUSH_POINT_DEG", "REPLAN_WHILE_RELEASING"}


class Refused(Exception):
    pass


def load(**extra):
    tree = ast.parse(PUSH_OPEN.read_text())
    body = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in NAMES)
        or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in SETTINGS)
    ]
    F = types.SimpleNamespace(
        PUSH_OPEN_TO_DEG=90,
        PUSH_OPEN_AWAY_M=0.1,
        PUSH_OPEN_FINISH_OUT_M=(0.25, 0.18),
        PUSH_RELEASE_REUSE_M=0.01,
        PUSH_OPEN_POINT_DEG=2,
    )
    pl = types.SimpleNamespace(START_TOL_DEG=1.0, _short_delta=lambda a, b: np.asarray(b) - np.asarray(a))
    scope = dict(
        np=np, pl=pl, F=F, Refused=Refused, copy=copy, threading=threading, copy_context=copy_context,
        say=lambda text: None, finish_pose=lambda door, out: ("finish", out),
        FridgeModel=lambda door: types.SimpleNamespace(cabinet=lambda: []),
        wait_settled=lambda ai, checkpoint=None: ai.get_state(),
        **extra,
    )  # fmt: skip
    exec(compile(ast.Module(body=body, type_ignores=[]), str(PUSH_OPEN), "exec"), scope)
    return scope


def test_the_options_are_off_by_default_and_checked():
    s = load()
    assert s["PUSH_FIRST"] is None and s["RELEASE_REPLAN"] == "search" and s["PLAN_DURING_PULL"] is False
    s["configure_planning"]([0.3, 0.0, 1.0], "same", True)
    assert s["PUSH_FIRST"] == (0.3, 0.0, 1.0) and s["RELEASE_REPLAN"] == "same" and s["PLAN_DURING_PULL"] is True
    s["configure_planning"]()
    assert s["PUSH_FIRST"] is None and s["PLAN_DURING_PULL"] is False
    for bad in (([0.3, 0.0], "search", False), ([0.3, 0.0, 0.5], "search", False), ([], "never", False)):
        with pytest.raises(ValueError):
            s["configure_planning"](*bad)
    with pytest.raises(ValueError, match="open_push_first"):  # a deferred push needs one known to plan
        s["configure_planning"]([], "search", True)


def test_the_reuse_tolerance_is_fixed_at_the_checked_limit():
    s = load()
    assert s["RELEASE_REUSE_M"] == 0.01
    s["configure_planning"](release_reuse_m=0.01)
    for bad in (0.005, 0.0101, 0.025, 0.05):
        with pytest.raises(ValueError, match="open_release_reuse_m"):
            s["configure_planning"](release_reuse_m=bad)


def test_the_push_points_are_every_2_deg_unless_set_and_never_coarser_than_6():
    s = load()
    assert s["PUSH_POINT_DEG"] == 2.0
    s["configure_planning"](push_point_deg=5.0)
    assert s["PUSH_POINT_DEG"] == 5.0
    for bad in (1.0, 10.0):
        with pytest.raises(ValueError, match="open_push_point_deg"):
            s["configure_planning"](push_point_deg=bad)


def pushes(plans):
    """A plan_push that plans only the placements in `plans`, and records what it was asked."""
    asked = []

    def plan_push(planner, door, q, pose, world, model=None, from_arm=False, finish=None, *, end_deg=90, **kw):
        asked.append((kw.get("only"), finish))
        if kw.get("only") in plans or (kw.get("only") is None and None in plans):
            return "motion", (0.3, 0.0, 1.0, False)
        return None, "in behind the door: cuRobo found no plan (IK_FAIL)"

    return asked, plan_push


def test_the_placement_tried_first_is_planned_alone_and_ends_the_search():
    asked, plan_push = pushes({(0.3, 0.0, 1.0)})
    plan = load(plan_push=plan_push)["plan_finished_push"]
    motion, _, words = plan(None, {}, None, None, [], first=(0.3, 0.0, 1.0))
    assert motion == "motion" and "tried first" in words
    assert asked == [((0.3, 0.0, 1.0), None)]  # one placement, no finish in front of the fridge: nothing else asked


def test_a_first_placement_that_does_not_plan_falls_back_to_the_whole_search():
    asked, plan_push = pushes({None})  # its push start is out of reach: asking again cannot help
    plan = load(plan_push=plan_push)["plan_finished_push"]
    motion, _, _ = plan(None, {}, None, None, [], first=(0.3, 0.0, 1.0))
    assert motion == "motion"
    assert asked[0] == ((0.3, 0.0, 1.0), None) and asked[1] == (None, ("finish", 0.25))


def test_a_first_placement_whose_push_fails_from_cuRobos_configuration_is_asked_once_more():
    asked = []

    def plan_push(planner, door, q, pose, world, model=None, from_arm=False, finish=None, *, end_deg=90, **kw):
        asked.append(kw.get("only"))
        if len(asked) == 1:
            return None, "onto the inner face, push to 90 deg and stop there: cuRobo rejects it"
        return "motion", (0.3, 0.0, 1.0, False)

    planner = types.SimpleNamespace(_cache={"leg": "plan"})
    plan = load(plan_push=plan_push)["plan_finished_push"]
    motion, _, words = plan(planner, {}, None, None, [], first=(0.3, 0.0, 1.0))
    assert motion == "motion" and "tried first" in words
    assert asked == [(0.3, 0.0, 1.0)] * 2 and planner._cache == {}


def test_without_a_first_placement_the_search_is_as_before():
    asked, plan_push = pushes({None})
    load(plan_push=plan_push)["plan_finished_push"](None, {}, None, None, [])
    assert asked == [(None, ("finish", 0.25))]


class After:
    def __init__(self, ok=True):
        self.motion, self.push, self.placement, self.finish = "exit", None, None, ""
        self.end_deg, self.chair_move, self.release_geometry, self.in_place = 90, 0.0, "estimate", False
        self.exit_only, self.ahead, self.ok = True, None, ok

    def plan(self, planner, door, q, pose, from_arm=False):
        if not self.ok:
            raise Refused("no placement plans")
        self.motion, self.exit_only = types.SimpleNamespace(q0=np.zeros(7)), False
        self.placement = (0.3, 0.0, 1.0, False)
        return True, "push-open OK"


PLANNER = types.SimpleNamespace(search=lambda: None, join=lambda motion, world: motion, checkpoint=lambda: None)


def test_a_push_planned_during_the_pull_replaces_the_exit_only_after_the_release():
    after = After()
    ahead = load()["PullAhead"](after, PLANNER, {"door_open_deg": 45}, np.zeros(7), None)
    ahead.thread.join()
    assert after.motion == "exit" and after.exit_only  # the checked exit is untouched while the pull runs
    assert "planned during the pull" in ahead.adopt(after)
    assert after.placement == (0.3, 0.0, 1.0, False) and not after.exit_only


def test_a_late_plan_that_fails_leaves_the_checked_exit():
    after = After(ok=False)
    ahead = load()["PullAhead"](after, PLANNER, {"door_open_deg": 45}, np.zeros(7), None)
    assert "failed" in ahead.adopt(after)
    assert after.motion == "exit" and after.exit_only


def test_the_exit_alone_is_never_run_as_the_push():
    """The arm at the exit's start, the door where it was planned: still planned again, because the exit has no push."""
    after = After()
    arm = types.SimpleNamespace(get_state=lambda: {"position": np.zeros(7), "ee_pos": np.zeros(7)})
    after.motion = types.SimpleNamespace(q0=np.zeros(7))
    said = load()["after_release"](after, PLANNER, arm, {"door_open_deg": 45})
    assert "from where the release ended" in said and not after.exit_only


@pytest.mark.parametrize(("moved_m", "passes"), ((0.005, 1), (0.016, 2)))
def test_a_door_measured_beyond_the_reuse_limit_is_planned_for_again_while_the_jaws_open(moved_m, passes):
    """The pull has ended: within the limit the plan made during the pull stands; beyond it a second plan is made
    against the measured door from the same start, and that is the one adopted."""
    doors = []

    class Measured(After):
        def plan(self, planner, door, q, pose, from_arm=False):
            doors.append(door["name"])
            self.release_geometry = np.array([[door["at"], 0.0], [door["at"], 0.4]])
            return super().plan(planner, door, q, pose)

    after = Measured()
    scope = load(release_geometry=lambda model, deg: np.array([[model.at, 0.0], [model.at, 0.4]]))
    scope["FridgeModel"] = lambda door: types.SimpleNamespace(cabinet=lambda: [], at=door["at"])
    ahead = scope["PullAhead"](after, PLANNER, {"name": "estimate", "at": 0.0, "door_open_deg": 45}, np.zeros(7), None)
    ahead.thread.join()
    ahead.measured({"name": "measured", "at": moved_m, "door_open_deg": 45})
    said = ahead.adopt(after)
    assert ahead.passes == passes and doors == ["estimate", "measured"][:passes]
    assert ("while the jaws opened" in said) is (passes == 2)
    assert after.release_geometry[0][0] == (moved_m if passes == 2 else 0.0)
