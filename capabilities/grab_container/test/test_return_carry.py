"""When cuRobo refuses the return home at planning, the held container backs off on the stream, then goes to the
first carry pose cuRobo plans, held level."""

import ast
from types import SimpleNamespace

import numpy as np
from test_grab_container_ui_flow import NODE, FakeCtx, make_real, scope  # noqa: F401 (scope: the fixture)

from grab_container import floor

EE = [0.62, -0.10, 0.33, 0.0, 0.7071, 0.0, 0.7071]


class StreamAbort(Exception):
    pass


def with_carry(scope):  # noqa: F811
    """node.py's _carry and its constants, which the harness's load() does not pick up, into the scope."""
    tree = ast.parse(NODE.read_text())
    keep = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and getattr(n.targets[0], "id", "") in ("BACK_OFF_M", "BACK_OFF_SPEED_MPS", "CARRY_POSES")
    ]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    keep += [m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "_carry"]
    scope.update(floor=floor)
    exec(compile(ast.fix_missing_locations(ast.Module(body=keep, type_ignores=[])), str(NODE), "exec"), scope)
    scope["Capability"]._carry = scope.pop("_carry")


def grab_with(scope, preset_error, carry_errors=(), stream_stop=None, approach=(0.8, -0.6, -0.17)):  # noqa: F811
    with_carry(scope)
    ctx = FakeCtx()
    node = make_real(scope, ctx, selected=np.array([0.8, -0.05, 0.23]))
    arm, poses, streamed = node.arm, [], []
    errors = list(carry_errors)
    arm.last_error = preset_error

    def plan_to_pose(pos, quat, start, hold=0):
        """cuRobo's plan to a carry pose; refused with the next of carry_errors when that is a planning error."""
        poses.append((np.asarray(pos), list(quat), "carry", {"orientation_hold": hold}))
        refused = bool(errors) and "PLANNING_FAILED" in errors[0]
        message = errors.pop(0) if refused else ""
        return SimpleNamespace(success=not refused, message=message, q=np.zeros((2, 7)), t=[0.0, 1.0])

    def stream_move(arm_, path, quat, speed, label, log, **kw):
        streamed.append((path, list(quat), speed, label))
        if stream_stop:
            raise StreamAbort(stream_stop)
        return {}

    arm.go_to_preset = lambda *a, **kw: arm.presets.append((a, kw)) or not preset_error
    arm.plan_to_pose = plan_to_pose
    node._run_plan = lambda plan, motion: errors.pop(0) if errors else ""
    arm.get_state = lambda: {"ee_pos": EE}
    real = scope["grasp"].grab
    scope["grasp"].grab = lambda *a, **kw: {**real(*a, **kw), "approach": list(approach)}
    scope["grasp"].stream = SimpleNamespace(
        stream_move=stream_move, Abort=StreamAbort, FilletPath=lambda p0, c, p1: SimpleNamespace(p0=p0, p1=p1)
    )
    try:
        out = node.execute("grab", {"execute": True}, ctx)
    finally:
        scope["grasp"].grab = real
    return out, poses, streamed


REFUSED = "go_to_preset home ended PLANNING_FAILED PRESET_SHAPE: 28.6 deg"


def test_a_refused_home_streams_back_then_carries_to_the_first_planned_pose(scope):  # noqa: F811
    out, poses, streamed = grab_with(scope, REFUSED, carry_errors=["carry ended PLANNING_FAILED IK_FAIL"])
    ((path, quat, speed, label),) = streamed
    assert label == "back off" and quat == EE[3:7] and speed == scope["BACK_OFF_SPEED_MPS"]
    h = np.array([0.8, -0.6, 0.0])
    assert np.allclose(path.p0, EE[:3]) and np.allclose(path.p1, np.array(EE[:3]) - scope["BACK_OFF_M"] * h)
    carries = [p for p in poses if p[2] == "carry"]
    assert len(carries) == 2  # the first refused at planning, the second taken
    assert np.allclose(carries[1][0], scope["CARRY_POSES"][1]) and carries[1][1] == EE[3:7]
    assert all(c[3]["orientation_hold"] == scope["HOLD_LEVEL"] for c in carries)
    assert out["backed_off"] and out["carried_to"] == list(scope["CARRY_POSES"][1]) and out["returned"] is False


def test_a_stop_on_the_back_off_holds_without_a_carry(scope):  # noqa: F811
    out, poses, _ = grab_with(scope, REFUSED, stream_stop="back off: force 12.4 N -- stopped, HOLDING HERE")
    assert not out["backed_off"] and out["carried_to"] is None and not [p for p in poses if p[2] == "carry"]


def test_a_carry_that_fails_once_moving_holds_and_tries_no_other(scope):  # noqa: F811
    out, poses, _ = grab_with(scope, REFUSED, carry_errors=["carry ended -11 halted: unexpected contact"])
    assert len([p for p in poses if p[2] == "carry"]) == 1 and out["carried_to"] is None


def test_a_home_that_fails_while_moving_holds(scope):  # noqa: F811
    out, poses, streamed = grab_with(scope, "go_to_preset home ended -11 halted: unexpected contact")
    assert streamed == [] and not [p for p in poses if p[2] == "carry"] and "backed_off" not in out


def test_home_reached_needs_no_carry(scope):  # noqa: F811
    out, poses, streamed = grab_with(scope, "")
    assert out["returned"] is True and streamed == [] and not [p for p in poses if p[2] == "carry"]
