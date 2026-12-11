"""The stationary hook keeps the checked push plan until its full route passes."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

MODULE = Path(__file__).resolve().parents[1] / "fridge_hook" / "open_door.py"


class Refused(Exception):
    pass


def setup_hook():
    tree = ast.parse(MODULE.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_plan_hook")
    after = Mock()
    after.plan.return_value = True, "released"
    after.motion.joined.q = np.zeros((3, 7))
    check = Mock()
    scope = dict(
        np=np,
        S=SimpleNamespace(bar_point=Mock(return_value=np.array([0.8, -0.2, 0.4]))),
        HOOK_ANGLE_DEG=94.0,
        HOOK_LAGS_DEG=(45.0, 55.0),
        HOOK_FIRM_DEG=0.0,
        HOOK_EXIT_LIMIT_MARGIN_DEG=9.0,
        time=SimpleNamespace(monotonic=lambda: 10.0),
        check_open=check,
        Refused=Refused,
        SweepBlocked=Refused,
        pl=SimpleNamespace(OverBudget=Refused),
        say=Mock(),
        swing_goals=Mock(),
        HookBackOff=lambda: after,
        opened=lambda door, angle: dict(door, door_open_deg=angle),
        closed_door=lambda geom, h, p, cand: {"closed_hold_pos": cand["bar"]},
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(MODULE), "exec"), scope)
    model = Mock()
    plan = dict(
        cand=dict(flip=False, h=np.zeros(3), pos=np.zeros(3), quat=np.array([0.0, 0.0, 0.0, 1.0])),
        model=model,
        approach=SimpleNamespace(q_end=np.zeros(7)),
    )
    planner = Mock()
    planner.deadline = None
    planner.limit_margin.return_value = 12.0
    planner.motion.return_value = (
        SimpleNamespace(q_end=np.ones(7), goals=[SimpleNamespace(pos=np.ones(3), quat=np.array([0.0, 0.0, 0.0, 1.0]))]),
        "",
    )
    return scope["_plan_hook"], planner, plan, after, check


def test_hook_uses_the_bar_anchor_and_joins_swing_and_exterior_exit():
    plan_hook, planner, baseline, after, check = setup_hook()
    bar = np.array([0.8, -0.2, 0.4])
    result = plan_hook(planner, baseline, {"n": np.array([-1.0, 0.0, 0.0])})
    assert result["cand"]["hook"] and result["door"]["hook"]
    np.testing.assert_array_equal(result["door"]["closed_hold_pos"], bar)
    assert result["swing_deg"] == 94.0
    assert result["after"] is after
    assert planner.join.call_count == 2
    check.assert_called_once_with(baseline["model"], planner.world, (96.0,), None)
    assert planner.deadline is None
    assert "hook" not in baseline["cand"]


def test_hook_retains_the_baseline_if_the_exterior_exit_fails():
    plan_hook, planner, baseline, after, _ = setup_hook()
    after.plan.return_value = False, "blocked"
    assert plan_hook(planner, baseline, {"n": np.array([-1.0, 0.0, 0.0])}) is None
    planner.join.assert_not_called()
    assert "hook" not in baseline["cand"]


def test_hook_declines_when_withdrawal_has_no_tracking_margin():
    plan_hook, planner, baseline, _, _ = setup_hook()
    planner.limit_margin.return_value = 8.0
    assert plan_hook(planner, baseline, {"n": np.array([-1.0, 0.0, 0.0])}) is None


def test_hook_refuses_if_the_door_sweep_gate_is_blocked():
    plan_hook, planner, baseline, _, check = setup_hook()
    check.side_effect = Refused("leg sweep blocked")
    assert plan_hook(planner, baseline, {"n": np.array([-1.0, 0.0, 0.0])}) is None
    planner.motion.assert_not_called()
    assert planner.deadline is None


def run_hook_pull(
    swing_ok, end_closure, *, finished=True, moment=-0.010, end_deg=94.0, polls=(), let_go=False, grip_until=None
):
    """execute_open's hook branch on stand-ins. `polls`: gripper readings the grip watch sees while the pull runs.
    `grip_until`: HOOK_GRIP_CHECK_UNTIL_DEG (None: the watch judges the whole pull, as before it)."""
    from contextlib import nullcontext

    from fridge_hook import pull_checks

    tree = ast.parse(MODULE.read_text())
    wanted = ("execute_open", "note_pull", "save_lost_door_angle", "may_let_go")
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    push = Mock()
    saved = Mock()
    scope = dict(
        timing=SimpleNamespace(timed=lambda _name: lambda fn: fn),
        np=np,
        F=SimpleNamespace(GRIP_DURING_SWING=True, PULL_GAINS={}, PULL_PATH_TOL_RAD=0.15, SWING_END_TOL_M=0.03),
        pl=SimpleNamespace(_short_delta=lambda a, b: np.asarray(b) - np.asarray(a)),
        dc=SimpleNamespace(DOOR_FILE=Mock()),
        relocalize=Mock(),
        save_door_geometry=saved,
        say=Mock(),
        C=pull_checks,
        ArcTrace=lambda arm, hold=None: nullcontext(),
        HookLoadTrace=lambda arm, door: nullcontext(SimpleNamespace(moment=lambda: moment, held_xy=[])),
        hand_angle=lambda door, pose: -end_deg,
        fit_circle=Mock(),
        Refused=Refused,
        GripLost=GripLost,
        P=push,
        GRASP_TRACK_ABORT_M=0.03,
        REPLAN_DEG=1.0,
        HOOK_ANGLE_DEG=94.0,
        HOOK_LET_GO=let_go,
        HOOK_CLOSURE=0.82,
        HOOK_FORCE=0.15,
        HOOK_GRIP_CHECK_UNTIL_DEG=grip_until,
        GRIP_CHECK="off",
        DOOR_ANGLE_CHECK="off",
        LAST_CHECKS={},
    )
    exec(compile(ast.Module(body=body, type_ignores=[]), str(MODULE), "exec"), scope)

    arm = Mock(spec=["get_state", "gripper"])
    opened = dict(position=np.zeros(7), ee_pos=np.zeros(7), gripper_pos=0.0)
    closed = dict(opened, gripper_pos=0.728)
    states = [opened, opened, opened, closed]
    states += [dict(closed, gripper_pos=value) for value in polls]  # a loss reads one more, for the door's angle
    arm.get_state.side_effect = [*states, dict(closed, gripper_pos=end_closure)]
    if grip_until is not None:  # the watch also reads the door's angle: only a gripper reading takes the next value
        values, before = iter([*polls, end_closure]), iter(states[:4])

        class Reading(dict):
            def __getitem__(self, key):
                return next(values, end_closure) if key == "gripper_pos" else dict.__getitem__(self, key)

        arm.get_state.side_effect = lambda: next(before, None) or Reading(closed)
    planner = Mock()

    def run(motion, label, **kwargs):
        if label == "swing":
            for _ in polls:
                kwargs["monitor"]._next = 0.0
                if kwargs["monitor"]():
                    planner.finished = False
                    return False
            planner.finished = finished
            return swing_ok
        return True

    planner.run.side_effect = run
    plan = dict(
        cand=dict(pos=np.zeros(3), hook=True),
        model=SimpleNamespace(df=SimpleNamespace(sign=-1)),
        door=dict(closed_hold_pos=[0.7, 0.0, 0.3], hinge=[0.8, 0.36, 0.3]),
        hinge_fields={},
        approach=Mock(),
        after=Mock(),
        swing_deg=94.0,
        swing=SimpleNamespace(q0=np.zeros(7), joined=SimpleNamespace(t=[0.0, 5.0])),
    )
    return scope, arm, planner, plan, push, saved


class GripLost(Refused):
    pass


def test_free_swinging_door_with_the_bar_in_the_jaws_is_released():
    # WS11-MON4: -0.010 N m over 14 samples, the jaws at 0.70 -- the old check stopped holding the handle
    scope, arm, planner, plan, push, saved = run_hook_pull(True, 0.70, moment=-0.010, polls=(0.728, 0.71, 0.70))
    assert scope["execute_open"](arm, planner, plan, fast=True)
    arm.gripper.assert_called_once_with(0.82, force=0.15)
    push._release.assert_called_once_with(arm, early=True, hold=True)  # open_hook_hold_before_release applies
    assert not plan["hook_short"]
    assert scope["LAST_CHECKS"]["grip"]["held"]
    scope["dc"].DOOR_FILE.unlink.assert_called_once()  # only the stale file, before the door file is written


def test_hook_pull_ending_short_lets_go_and_does_not_count():
    scope, arm, planner, plan, push, _ = run_hook_pull(False, 0.71, end_deg=70.0, polls=(0.728, 0.71))
    assert scope["execute_open"](arm, planner, plan, fast=True)  # run() backs off, then reports the short open
    push._release.assert_called_once()
    assert plan["hook_short"] and plan["after"].replan


def test_hook_stopped_part_way_keeps_the_door_file_for_release_only():
    scope, arm, planner, plan, push, saved = run_hook_pull(False, 0.72, finished=False, end_deg=30.0)
    assert not scope["execute_open"](arm, planner, plan, fast=True)
    push._release.assert_not_called()
    scope["dc"].DOOR_FILE.unlink.assert_called_once()
    assert saved.call_args.kwargs["door_open_deg"] == 30.0


def test_hook_bar_leaving_the_jaws_stops_the_pull():
    scope, arm, planner, plan, push, saved = run_hook_pull(True, 0.82, polls=(0.728, 0.80, 0.82, 0.82, 0.82))
    with pytest.raises(GripLost, match="GRIP LOST"):
        scope["execute_open"](arm, planner, plan, fast=True)
    push._release.assert_not_called()
    assert scope["LAST_CHECKS"]["grip"]["lost"]["closure"] == 0.82
    # 12-09: the door file still said the firm pull's 8 deg, and the close refused the open door
    assert saved.call_args.kwargs == {"door_open_deg": 94.0, "open_sign": -1}


@pytest.mark.parametrize(
    "end_deg, counts",
    [
        (94.0, True),  # 12-09 170926: the door pulled open, then the jaws crept 0.05 closed
        (82.0, False),  # 12-09 170459: short of the open band
        (30.0, False),  # any angle: the jaws were on the bar
    ],
)
def test_a_grip_lost_in_the_light_pull_lets_go_and_backs_off(end_deg, counts):
    polls = (0.728, 0.80, 0.82, 0.82, 0.82)
    scope, arm, planner, plan, push, saved = run_hook_pull(True, 0.82, end_deg=end_deg, polls=polls, let_go=True)
    assert scope["execute_open"](arm, planner, plan, fast=True)  # run() backs off and goes home
    push._release.assert_called_once_with(arm, early=True, hold=True)  # the jaws open first
    assert plan["after"].replan  # the back-off planned again from where the arm stopped
    assert plan["hook_short"] is not counts
    assert plan["hook_grip_lost_deg"] == pytest.approx(end_deg)
    assert saved.call_args.kwargs["door_open_deg"] == pytest.approx(end_deg)
    assert scope["LAST_CHECKS"]["grip"]["lost"]["closure"] == 0.82


def test_with_let_go_off_a_grip_loss_stops_at_the_handle():
    polls = (0.728, 0.80, 0.82, 0.82, 0.82)
    scope, arm, planner, plan, push, saved = run_hook_pull(True, 0.82, end_deg=82.0, polls=polls, let_go=False)
    with pytest.raises(GripLost, match="release_only"):
        scope["execute_open"](arm, planner, plan, fast=True)
    push._release.assert_not_called()
    assert saved.call_args.kwargs["door_open_deg"] == pytest.approx(82.0)


@pytest.mark.parametrize("end_deg", [94.0, 82.0])  # the 12-09 losses: past HOOK_GRIP_CHECK_UNTIL_DEG
def test_a_loosening_most_of_the_way_through_the_pull_is_not_a_loss(end_deg):
    polls = (0.728, 0.80, 0.82, 0.82, 0.82)
    scope, arm, planner, plan, push, saved = run_hook_pull(
        True, 0.82, end_deg=end_deg, polls=polls, let_go=True, grip_until=70.0
    )
    assert scope["execute_open"](arm, planner, plan, fast=True)  # the pull ran to its end
    assert planner.finished
    grip = scope["LAST_CHECKS"]["grip"]
    assert "lost" not in grip and grip["held"] and grip["loosened_unchecked"]["closure"] == pytest.approx(0.82)
    assert "hook_grip_lost_deg" not in plan  # the open is judged by the angle the hand reached, as any other
    assert plan["hook_short"] is (end_deg < 90.0)
    push._release.assert_called_once_with(arm, early=True, hold=True)
    assert saved.call_args.kwargs["door_open_deg"] == pytest.approx(end_deg)


def test_a_loss_before_the_pull_is_most_of_the_way_still_stops_it():
    polls = (0.728, 0.80, 0.82, 0.82, 0.82)
    scope, arm, planner, plan, push, saved = run_hook_pull(
        True, 0.82, end_deg=30.0, polls=polls, let_go=False, grip_until=70.0
    )
    with pytest.raises(GripLost, match="GRIP LOST with the door about 30 deg open"):
        scope["execute_open"](arm, planner, plan, fast=True)
    assert not planner.finished
    push._release.assert_not_called()


def test_the_jaws_closing_on_the_bar_marks_the_grasp():
    scope, arm, planner, plan, push, _ = run_hook_pull(True, 0.70, polls=(0.728, 0.71, 0.70))
    assert "grasped" not in plan
    scope["execute_open"](arm, planner, plan, fast=True)
    assert plan["grasped"] is True


@pytest.mark.parametrize(
    "lost, hand, door_deg",
    [
        ({"door_deg": -82.4}, 85.0, 82.4),  # where the jaws lost the bar: the door is free from there
        ({"door_deg": None}, 85.0, 85.0),  # no angle at the loss: the hand's at the stop
        (None, 94.5, 94.5),  # empty jaws at the end (is_empty), no loss latched
        ({"door_deg": None}, float("nan"), None),  # neither: the file is left as it is
    ],
)
def test_a_grip_loss_saves_the_angle_the_door_reached(lost, hand, door_deg):
    scope, *_, saved = run_hook_pull(True, 0.82)
    scope["save_lost_door_angle"](SimpleNamespace(lost=lost), hand, -1)
    if door_deg is None:
        saved.assert_not_called()
    else:
        assert saved.call_args.kwargs == {"door_open_deg": pytest.approx(door_deg), "open_sign": -1}


def test_hook_fingers_reopened_is_not_a_success():
    scope, arm, planner, plan, push, _ = run_hook_pull(True, 0.0)
    assert not scope["execute_open"](arm, planner, plan, fast=True)
    push._release.assert_not_called()


def test_hook_close_on_nothing_opens_and_refuses_before_the_pull():
    scope, arm, planner, plan, push, _ = run_hook_pull(True, 0.82)
    states = list(arm.get_state.side_effect)
    arm.get_state.side_effect = [*states[:3], dict(states[3], gripper_pos=0.82)]
    with pytest.raises(Refused, match="met no bar"):
        scope["execute_open"](arm, planner, plan, fast=True)
    push._release.assert_called_once()
    assert planner.run.call_count == 1  # the approach only


# 1.1 deg: the arm settling when the jaws let a door with 1.2 N m of hinge friction go (WS11-HOOK2 rehearsal)
@pytest.mark.parametrize(("settled_deg", "plans"), [(0.1, 1), (1.1, 2)], ids=["arm-still", "arm-settled"])
def test_release_only_after_a_hook_stop_backs_off_along_the_hand(settled_deg, plans):
    tree = ast.parse(MODULE.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "release_back_off")
    tried = []

    class HookBackOff:
        def __init__(self, distance):
            self.distance, self.motion = distance, f"hook {distance}"

        def plan(self, planner, door, q, pose, from_arm=False):
            tried.append(self.distance)
            return self.distance <= 0.04, "J6 within 6 deg of its limit"

    push = Mock()
    push.wait_settled.side_effect = lambda ai, checkpoint=None: ai.get_state()  # one read: the arm already still
    planner = Mock()
    planner.run.return_value = True
    scope = dict(
        np=np,
        say=Mock(),
        load_door=lambda: dict(hook=True, door_open_deg=0.0),
        hand_angle=lambda door, pose: -31.0,
        opened=lambda door, angle: dict(door, door_open_deg=angle),
        FridgeModel=Mock(),
        HookBackOff=HookBackOff,
        HOOK_RELEASE_BACK_OFFS_M=(0.05, 0.04, 0.03),
        P=push,
        pl=SimpleNamespace(_short_delta=lambda a, b: np.asarray(b) - np.asarray(a), START_TOL_DEG=1.0),
        Refused=Refused,
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(MODULE), "exec"), scope)
    arm = Mock()
    held = dict(position=np.zeros(7), ee_pos=np.zeros(7))
    arm.get_state.side_effect = [held, dict(held, position=np.full(7, np.radians(settled_deg)))]
    assert scope["release_back_off"](arm, planner, True)
    assert tried == [0.05, 0.04] * plans
    push.plan_back_off.assert_not_called()
    push._release.assert_called_once_with(arm, hold=True)  # a hook door: open_hook_hold_before_release applies
    assert planner.run.call_args.args[0] == "hook 0.04"


def test_hook_preserves_the_callers_deadline_for_the_fallback():
    tree = ast.parse(MODULE.read_text())
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_select_open_plan"
    )
    planner = SimpleNamespace(deadline=28.0)
    deadlines = []

    def decline_hook(*args):
        deadlines.append(planner.deadline)

    def check_fallback():
        deadlines.append(planner.deadline)
        return "fast"

    scope = dict(
        HOOK_PREFLIGHT_S=12.0,
        time=SimpleNamespace(monotonic=lambda: 10.0),
        _hook_preflight=decline_hook,
        say=Mock(),
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(MODULE), "exec"), scope)
    assert scope["_select_open_plan"](planner, {}, None, None, True, check_fallback) == "fast"
    assert deadlines == [22.0, 28.0]
    assert planner.deadline == 28.0


def test_hook_without_fallback_refuses_before_any_motion():
    tree = ast.parse(MODULE.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_select_open_plan")
    scope = dict(
        HOOK_PREFLIGHT_S=40.0,
        time=SimpleNamespace(monotonic=lambda: 10.0),
        _hook_preflight=lambda *args: None,
        say=Mock(),
        Refused=Refused,
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(MODULE), "exec"), scope)
    fallback = Mock()
    with pytest.raises(Refused, match="hook_fallback false"):
        scope["_select_open_plan"](SimpleNamespace(deadline=None), {}, None, None, True, fallback, hook_only=True)
    fallback.assert_not_called()


# --- firm, then light (WS11-HOOK3, open_hook_firm_deg) ----------------------------------------------------------------


def test_the_hand_turns_with_the_door_until_lag_from():
    from scipy.spatial.transform import Rotation

    from fridge_hook import side_grasp

    cand = dict(bar=[0.70, 0.04, 0.3], pos=[0.66, 0.04, 0.3], quat=[0.0, 0.0, 0.0, 1.0])
    df = SimpleNamespace(hinge=np.array([0.78, 0.40, 0.3]), sign=-1)
    degs = [4.0, 8.0, 51.0, 94.0]
    plain = side_grasp.swing_poses(cand, df, 94.0, 65.0, degs)
    late = side_grasp.swing_poses(cand, df, 94.0, 65.0, degs, lag_from=8.0)

    def turned(pose):
        return -Rotation.from_quat(pose[1]).as_euler("zyx", degrees=True)[0]

    assert [round(turned(p), 6) for p in late[:2]] == [4.0, 8.0]  # with the door: the bar does not turn in the jaws
    assert turned(plain[1]) == pytest.approx(8.0 - 65.0 * 8.0 / 94.0)  # the one-stage pull asks 5.5 deg of the bar by 8
    assert turned(late[2]) == pytest.approx(51.0 - 32.5)
    np.testing.assert_allclose(late[3][0], plain[3][0])  # the same end pose: the withdrawal check is unchanged
    np.testing.assert_allclose(late[3][1], plain[3][1])


def test_opening_force_is_the_part_of_the_hand_force_along_the_handles_arc():
    from fridge_hook import pull_checks

    # hinge to the left of the handle (+y), the door opens clockwise seen from above (sign -1): the handle moves to -x
    args = dict(hinge=[0.78, 0.40], held=[0.78, 0.0, 0.3], sign=-1)
    assert pull_checks.opening_force([30.0, 5.0, 1.0], [0.0, 5.0, 9.0], **args) == pytest.approx(30.0)
    assert pull_checks.opening_force([0.0, 20.0, 0.0], [0.0, 0.0, 0.0], **args) == pytest.approx(0.0)


class FirmArm:
    """Jaws that stall on a bar at 0.735 firm and 0.727 light, and the driver's hand force."""

    def __init__(self, hold_force, light_closure=0.727):
        self.jaw, self.calls, self.force, self.hold_force = 0.0, [], np.zeros(3), np.asarray(hold_force, float)
        self.light_closure, self.deg = light_closure, 0.0
        self.joints = np.zeros(7)

    def get_state(self):
        return dict(position=self.joints, ee_pos=np.array([0.7, 0.0, 0.3, 0, 0, 0, 1.0]), gripper_pos=self.jaw)

    def gripper(self, position, force=None, **kwargs):
        self.calls.append((round(position, 3), force))
        self.jaw = min(position, self.light_closure if force == 0.15 else 0.735)

    def ee_state(self):
        return SimpleNamespace(force=self.force)


def run_firm_pull(
    hold_force=(3.0, 0.0, 0.0), *, firm_polls=(), light_polls=(), firm_end_deg=8.0, settled_deg=0.0, **arm
):
    from contextlib import nullcontext

    from fridge_hook import pull_checks

    tree = ast.parse(MODULE.read_text())
    wanted = (
        "execute_open",
        "note_pull",
        "hook_firm_pull",
        "hand_force",
        "held_point",
        "save_lost_door_angle",
        "may_let_go",
    )
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    ai = FirmArm(hold_force, **arm)

    def confirm_grasp(arm):
        arm.gripper(1.0, force=0.5)

    scope = dict(
        timing=SimpleNamespace(timed=lambda _name: lambda fn: fn),
        np=np,
        time=SimpleNamespace(monotonic=lambda: 0.0, sleep=lambda s: None),
        F=SimpleNamespace(PULL_GAINS={}, PULL_PATH_TOL_RAD=0.15, SWING_END_TOL_M=0.03),
        pl=SimpleNamespace(_short_delta=lambda a, b: np.asarray(b) - np.asarray(a)),
        dc=SimpleNamespace(DOOR_FILE=Mock()),
        relocalize=Mock(),
        save_door_geometry=Mock(),
        say=Mock(),
        C=pull_checks,
        HookLoadTrace=lambda arm, door: nullcontext(SimpleNamespace(moment=lambda: 0.2, held_xy=[])),
        hand_angle=lambda door, pose: -ai.deg,
        fit_circle=Mock(),
        swing_goals=Mock(return_value=["again"]),
        confirm_grasp=confirm_grasp,
        Refused=Refused,
        GripLost=GripLost,
        P=Mock(),
        GRASP_TRACK_ABORT_M=0.03,
        REPLAN_DEG=1.0,
        HOOK_ANGLE_DEG=94.0,
        HOOK_LET_GO=False,
        HOOK_CLOSURE=0.82,
        HOOK_FORCE=0.15,
        HOOK_GRIP_CHECK_UNTIL_DEG=None,
        HOOK_FIRM_DEG=8.0,
        HOOK_FIRM_SHORT_DEG=2.0,
        HOOK_RELAX_OPEN=0.04,
        HOOK_RELAX_MAX_FORCE_N=13.0,
        HOOK_RELAX_REPLAN_DEG=0.5,
        GRIP_CHECK="off",
        DOOR_ANGLE_CHECK="off",
        LAST_CHECKS={},
    )
    exec(compile(ast.Module(body=body, type_ignores=[]), str(MODULE), "exec"), scope)
    planner = Mock()
    planner.motion.return_value = (SimpleNamespace(q0=np.zeros(7), joined=SimpleNamespace(t=[0.0, 9.0])), None)
    ran = []

    def run(motion, label, **kwargs):
        ran.append(motion)
        planner.finished = True
        if label != "swing":
            return True
        first = motion is plan["swing"]
        for value in (firm_polls or (ai.jaw, ai.jaw)) if first else light_polls:
            ai.jaw = value
            kwargs["monitor"]._next = 0.0
            if kwargs["monitor"]():
                planner.finished = False
                return False
        if first:
            ai.deg, ai.force = firm_end_deg, ai.hold_force
            ai.joints = np.full(7, np.radians(settled_deg))
        else:
            ai.deg = 94.0
        return True

    planner.run.side_effect = run
    plan = dict(
        cand=dict(pos=np.array([0.7, 0.0, 0.3]), hook=True),
        model=SimpleNamespace(df=SimpleNamespace(sign=-1), cabinet=Mock()),
        door=dict(closed_hold_pos=[0.7, 0.0, 0.3], hinge=[0.7, 0.4, 0.3]),
        hinge_fields={},
        approach=Mock(),
        after=Mock(),
        swing_deg=94.0,
        lag=65.0,
        swing=SimpleNamespace(q0=np.zeros(7), joined=SimpleNamespace(t=[0.0, 3.0])),
        light_swing=SimpleNamespace(q0=np.zeros(7), joined=SimpleNamespace(t=[0.0, 16.0])),
    )
    return scope, ai, planner, plan, ran


def ran_light(plan, ran):
    return any(motion is plan["light_swing"] for motion in ran)


def test_firm_then_light_closes_firm_pulls_through_the_seal_loosens_at_rest_and_finishes():
    scope, ai, planner, plan, ran = run_firm_pull(
        firm_polls=(0.735, 0.735, 0.735), light_polls=(0.727, 0.730, 0.748, 0.748)
    )
    assert scope["execute_open"](ai, planner, plan, fast=True)
    # the Standard close, then a little open and the hook's light close: never the light pinch at the seal
    assert ai.calls == [(1.0, 0.5), (0.695, 0.15), (0.82, 0.15)]
    assert ran[1] is plan["swing"] and ran[2] is plan["light_swing"] and len(ran) == 3
    squeeze = scope["LAST_CHECKS"]["hook_squeeze"]
    assert squeeze["firm_closure"] == 0.735 and squeeze["light_closure"] == 0.727
    assert squeeze["opening_force_at_switch_n"] == pytest.approx(3.0)
    # the grip watch is latched again on the light close: the jaws moving 0.735 -> 0.727 -> 0.748 is no loss
    grip = scope["LAST_CHECKS"]["grip"]
    assert grip["held"] and grip["closure_at_grasp"] == 0.727 and grip["closure_max"] == 0.748
    scope["P"]._release.assert_called_once()
    assert not plan["hook_short"]


def test_firm_then_light_does_not_loosen_while_the_door_still_resists():
    scope, ai, planner, plan, ran = run_firm_pull(hold_force=(30.0, 0.0, 0.0))
    assert not scope["execute_open"](ai, planner, plan, fast=True)
    assert ai.calls == [(1.0, 0.5)]  # the jaws stay firm on the bar
    assert not ran_light(plan, ran)
    assert "still resists" in scope["LAST_CHECKS"]["hook_squeeze"]["stopped"]
    assert scope["save_door_geometry"].call_args.kwargs["door_open_deg"] == 8.0  # release_only backs off against it
    scope["P"]._release.assert_not_called()


def test_firm_then_light_does_not_loosen_when_the_firm_pull_ends_short():
    scope, ai, planner, plan, ran = run_firm_pull(firm_end_deg=4.0)
    assert not scope["execute_open"](ai, planner, plan, fast=True)
    assert ai.calls == [(1.0, 0.5)] and not ran_light(plan, ran)


def test_a_bar_lost_in_the_firm_pull_stops_the_arm():
    scope, ai, planner, plan, ran = run_firm_pull(firm_polls=(0.735, 0.80, 0.95, 0.98, 0.98))
    with pytest.raises(GripLost, match="in the firm pull"):
        scope["execute_open"](ai, planner, plan, fast=True)
    assert ai.calls == [(1.0, 0.5)] and not ran_light(plan, ran)
    scope["P"]._release.assert_not_called()


def test_a_bar_lost_after_the_jaws_loosen_stops_the_arm():
    scope, ai, planner, plan, ran = run_firm_pull(light_polls=(0.727, 0.80, 0.82, 0.82, 0.82))
    with pytest.raises(GripLost, match="GRIP LOST"):
        scope["execute_open"](ai, planner, plan, fast=True)
    assert scope["LAST_CHECKS"]["grip"]["lost"]["closure"] == 0.82
    scope["P"]._release.assert_not_called()
    # 12-09: the door file kept the firm pull's angle, and the close after it refused the open door. The
    # light pull's loss writes it again: the angle at the loss
    calls = scope["save_door_geometry"].call_args_list
    saved = [c.kwargs["door_open_deg"] for c in calls if "door_open_deg" in c.kwargs]
    assert len(saved) == 2  # the firm pull's, then the loss's
    assert saved[-1] == pytest.approx(abs(scope["LAST_CHECKS"]["grip"]["lost"]["door_deg"]))


def test_a_light_close_that_meets_no_bar_stops_before_the_rest_of_the_pull():
    scope, ai, planner, plan, ran = run_firm_pull(light_closure=0.82)
    with pytest.raises(GripLost, match="met no bar"):
        scope["execute_open"](ai, planner, plan, fast=True)
    assert not ran_light(plan, ran)


def test_the_rest_of_the_pull_is_planned_again_if_the_arm_settled_when_the_jaws_loosened():
    scope, ai, planner, plan, ran = run_firm_pull(settled_deg=0.8)
    assert scope["execute_open"](ai, planner, plan, fast=True)
    scope["swing_goals"].assert_called_once_with(plan["model"], plan["cand"], 94.0, 65.0, (8.0, 94.0), 8.0)
    assert ran[-1] is planner.motion.return_value[0] and not ran_light(plan, ran)


def test_plan_hook_firm_then_light_plans_the_pull_in_two_parts():
    plan_hook, planner, baseline, after, _ = setup_hook()
    plan_hook.__globals__["HOOK_FIRM_DEG"] = 8.0
    firm = SimpleNamespace(q_end=np.zeros(7), goals=[SimpleNamespace(pos=np.zeros(3), quat=np.array([0, 0, 0, 1.0]))])
    rest = planner.motion.return_value[0]
    planner.motion.side_effect = [(firm, ""), (rest, "")]
    result = plan_hook(planner, baseline, {"n": np.array([-1.0, 0.0, 0.0])})
    assert result["swing"] is firm and result["light_swing"] is rest
    goals = plan_hook.__globals__["swing_goals"]
    assert [call.args[4:] for call in goals.call_args_list] == [((0.0, 8.0), 8.0), ((8.0, 94.0), 8.0)]
    assert planner.join.call_count == 3


def test_hook_lineup_is_the_front_grasps_first_unless_set():
    tree = ast.parse(MODULE.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_hook_preflight")
    used = []

    def scope(lineup):
        planner = Mock()
        planner.preflight_start.return_value = False
        planner.motion.return_value = (None, "no plan")
        names = dict(
            np=np,
            F=SimpleNamespace(GRASP="auto", START_JOINTS_DEG=[0.0] * 7),
            grasp_candidates=lambda geom, kind, pitches: [dict(pitch=pitches[0], flip=False, h=0, pos=0)],
            FridgeModel=Mock(),
            closed_door=Mock(),
            standoffs=lambda cand: [0.12, 0.08],
            approach_goals=lambda model, cand, standoff: used.append(standoff),
            _library_hints=lambda planner, geom, cand, standoff: (None, None),  # no plan library
            LIBRARY_REFUSE=False,
            _hook_from=lambda planner, goals, q0, model, cand, geom, lags: None,
            HOOK_LINEUP_M=lineup,
            HOOK_TILT_DEG=5,
            say=Mock(),
            Refused=Refused,
        )
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(MODULE), "exec"), names)
        return names["_hook_preflight"](planner, {}, np.zeros(7), None)

    assert scope(0.0) is None and scope(0.08) is None
    assert used == [0.12, 0.08]


@pytest.mark.parametrize("home_speed", [None, 1.0])
def test_optional_home_keeps_the_open_door_and_omits_the_handle_padding(home_speed):
    tree = ast.parse(MODULE.read_text())
    back_off = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "HookBackOff")
    execute = next(node for node in back_off.body if isinstance(node, ast.FunctionDef) and node.name == "execute")
    model = Mock()
    planner = Mock()
    arm = Mock()
    arm.get_state.return_value = {"position": np.zeros(7)}
    planned = SimpleNamespace(
        title="back off after hook pull", motion=SimpleNamespace(q0=np.zeros(7)), home_speed=home_speed
    )
    scope = {
        "np": np,
        "pl": SimpleNamespace(START_TOL_DEG=2.0, _short_delta=np.subtract),
        "P": SimpleNamespace(wait_settled=lambda ai, checkpoint=None: ai.get_state()),
        "say": Mock(),
        "load_door": lambda: {"door_open_deg": 94.0},
        "FridgeModel": Mock(return_value=model),
        "HOOK_HOME_PRESET": "home",
        "PRESET_JOINTS": None,  # open_hook_home_ahead off (or no joints): go_to_preset after the back-off
    }
    exec(compile(ast.Module(body=[execute], type_ignores=[]), str(MODULE), "exec"), scope)
    assert scope["execute"](planned, arm, planner)
    model.no_handle.assert_called_once_with(94.0)
    model.full.assert_not_called()
    planner.push_world.assert_called_once_with(model.no_handle.return_value, "the open door, no handle")
    if home_speed is None:
        arm.go_to_preset.assert_called_once_with("home")
    else:  # as fast as the approach came in
        arm.go_to_preset.assert_called_once_with("home", speed_scale=home_speed)


def test_the_contact_thresholds_are_raised_at_the_handle_before_the_jaws_close():
    scope, arm, planner, plan, push, saved = run_hook_pull(True, 0.70, polls=(0.728, 0.71, 0.70))
    events = []
    arm.gripper.side_effect = lambda *a, **k: events.append("jaws")
    ran = lambda: [move.args[1] for move in planner.run.call_args_list]  # noqa: E731
    assert scope["execute_open"](arm, planner, plan, fast=True, on_contact=lambda on: events.append((on, ran())))
    assert events == [((True, ["approach"])), "jaws"]  # the approach ran on the driver's default
