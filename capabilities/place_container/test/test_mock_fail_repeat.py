"""Offline tests of mock_fail_repeat (box_opening/microwave's convention, applied here): in the mock, _mock()
cycles through MOCK_FAILURE_CYCLE["place"] before ever letting a goal succeed, so a live UI run's every
retry panel gets rehearsed, one press at a time, in the order a real run would meet them. mock_fail (the
older, manual one-shot phase picker) still wins over the cycle. No ROS or hardware: node._mock and
node._mock_outcome are loaded through `ast`, as test_place_container_ui_flow.py does for _place_here.

    python3 -m pytest -q capabilities/place_container/test/test_mock_fail_repeat.py
"""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/place_container/place_container/node.py"
sys.path.insert(0, str(ROOT / "shared/capability_ui"))

from place_container import ui  # noqa: E402


def load(path, names, methods, **scope):
    tree = ast.parse(path.read_text())
    body = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets)]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    body.append(cls)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    return scope


def engine_classes():
    tree = ast.parse((ROOT / "capability_engine/capability_engine/engine.py").read_text())
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ("EngineError", "Cancelled")]
    scope = {}
    exec(compile(ast.Module(body=classes, type_ignores=[]), "engine.py", "exec"), scope)
    return scope["EngineError"], scope["Cancelled"]


EngineError, Cancelled = engine_classes()


class FakeCtx:
    def __init__(self):
        self.progressed = []

    def checkpoint(self):
        pass

    def progress(self, phase, pct, message="", pausable=True):
        self.progressed.append((phase, pct, message, pausable))


@pytest.fixture
def scope():
    fake_time = Mock(sleep=lambda s: None)  # ui.MOCK_PHASE_S (1.0 s) a phase: no real waiting in a test
    return load(
        NODE,
        {"MOCK_FAILURE_CYCLE"},
        {"_mock", "_mock_outcome"},
        EngineError=EngineError,
        ui=ui,
        time=fake_time,
    )


def node(scope, mock_fail_repeat=1, mock_fail=""):
    n = scope["Capability"]()
    n.cfg = {"mock_fail_repeat": mock_fail_repeat, "mock_fail": mock_fail}
    n._mock_attempts = {}
    return n


def run(n, ctx, action_id="place", mock_fail=None):
    params = {} if mock_fail is None else {"mock_fail": mock_fail}
    return n._mock(action_id, params, ctx)


def test_cycles_through_every_failure_then_always_succeeds(scope):
    n, ctx = node(scope), FakeCtx()
    cycle = scope["MOCK_FAILURE_CYCLE"]["place"]
    for _phase, message in cycle:
        with pytest.raises(EngineError) as raised:
            run(n, ctx)
        assert raised.value.error_code == "refused"
        assert message in str(raised.value)
    # every entry has had its turn: the mock succeeds unconditionally (no real planner to ask here)
    result = run(n, ctx)
    assert result == {"executed": False, "mock": True}


def test_place_here_shares_the_same_cycle_as_place(scope):
    n, ctx = node(scope), FakeCtx()
    message = scope["MOCK_FAILURE_CYCLE"]["place"][0][1]
    with pytest.raises(EngineError) as raised:
        run(n, ctx, action_id="place_here")
    assert message in str(raised.value)
    # the count advanced regardless of which of the two action_ids made the call
    with pytest.raises(EngineError) as raised:
        run(n, ctx, action_id="place")
    assert scope["MOCK_FAILURE_CYCLE"]["place"][1][1] in str(raised.value)


def test_a_none_phase_fires_before_any_progress_is_reported(scope):
    n, ctx = node(scope), FakeCtx()
    phase, message = scope["MOCK_FAILURE_CYCLE"]["place"][0]
    assert phase is None
    with pytest.raises(EngineError) as raised:
        run(n, ctx)
    assert message in str(raised.value)
    assert ctx.progressed == []  # the gate fires before the phase loop ever reports progress


def test_a_phase_entry_fires_once_progress_reaches_it(scope):
    n, ctx = node(scope, mock_fail_repeat=1), FakeCtx()
    cycle = scope["MOCK_FAILURE_CYCLE"]["place"]
    # advance the cycle to the first "carry"-tagged entry
    carry_index = next(i for i, (phase, _m) in enumerate(cycle) if phase == "carry")
    for _ in range(carry_index):
        with pytest.raises(EngineError):
            run(n, ctx)
    with pytest.raises(EngineError):
        run(n, ctx)
    assert ctx.progressed[-1][0] == "carry" and ctx.progressed[-1][1] == 0.0


def test_repeat_2_fires_each_failure_twice_before_the_next(scope):
    n, ctx = node(scope, mock_fail_repeat=2), FakeCtx()
    cycle = scope["MOCK_FAILURE_CYCLE"]["place"]
    for _phase, message in cycle:
        for _ in range(2):
            with pytest.raises(EngineError) as raised:
                run(n, ctx)
            assert message in str(raised.value)
    assert run(n, ctx)["executed"] is False


def test_repeat_0_disables_the_cycle_always_succeeds(scope):
    n, ctx = node(scope, mock_fail_repeat=0), FakeCtx()
    assert run(n, ctx) == {"executed": False, "mock": True}
    assert run(n, ctx) == {"executed": False, "mock": True}  # still succeeds every time, as before mock_fail_repeat


def test_mock_fail_still_wins_over_the_cycle(scope):
    n, ctx = node(scope), FakeCtx()
    with pytest.raises(EngineError) as raised:
        run(n, ctx, mock_fail="lower")
    assert "a failure at 'lower', as asked (mock_fail)" in str(raised.value)
    # the cycle's own count did not advance: the next call with no mock_fail still gets the cycle's first entry
    message = scope["MOCK_FAILURE_CYCLE"]["place"][0][1]
    with pytest.raises(EngineError) as raised:
        run(n, ctx)
    assert message in str(raised.value)


def test_mark_retreat_reset_always_succeed_in_mock(scope):
    n, ctx = node(scope), FakeCtx()
    for action_id in ("mark", "retreat", "reset"):
        assert run(n, ctx, action_id=action_id) == {"executed": False, "mock": True}


@pytest.mark.parametrize(
    "refusal,fails",
    [
        ("back to the start: a joint moves 173 deg (empty hand: big_turn allows it)", False),  # refused, nothing moved
        ("STOPPED in reset: ABORTED -- the arm stopped on the way back", True),  # it moved and was stopped (e-stop)
    ],
)
def test_place_here_after_the_place_a_stopped_reset_fails_a_refused_one_is_placed_not_back(refusal, fails):
    EngineError, _ = engine_classes()

    class Refused(Exception):
        pass

    plan = SimpleNamespace(Refused=Refused, Model=lambda *a: "model")
    scope = load(NODE, [], ["_act"], plan=plan, EngineError=EngineError, ArmError=RuntimeError)
    node = scope["Capability"].__new__(scope["Capability"])
    node.cfg = {"allow_execute": True, "return_mode": "legacy", "tip_past_tool": 0.06, "pitch_deg": 5.0}
    node.mock = False
    node.get_logger = lambda: SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)
    node._place = lambda *a: {"executed": True}
    node._reset = Mock(side_effect=Refused(refusal))
    ctx = SimpleNamespace(progress=lambda *a, **k: None)
    if fails:
        with pytest.raises(EngineError, match="STOPPED in reset"):
            node._act("place_here", {"x": 0.8, "y": 0.0, "table_z": 0.2}, ctx)
    else:
        result = node._act("place_here", {"x": 0.8, "y": 0.0, "table_z": 0.2}, ctx)
        assert result["executed"] and "173 deg" in result["not_back"]


def home_node(went, last_error=""):
    class Refused(Exception):
        pass

    EngineError, _ = engine_classes()
    plan = SimpleNamespace(
        Refused=Refused, Model=lambda *a: "model", explain_failure=lambda error, legs: f"{legs[0]}: {error}"
    )
    scope = load(NODE, [], ["_act", "_home", "_speed"], plan=plan, EngineError=EngineError, ArmError=RuntimeError)
    node = scope["Capability"].__new__(scope["Capability"])
    node.cfg = {
        "allow_execute": True,
        "return_mode": "legacy",
        "carry_targets": "level",
        "tip_past_tool": 0.06,
        "pitch_deg": 5.0,
        "go_to_speed_scale": 0.6,
        "speed_up": 1.5,
    }
    node.mock = False
    node.get_logger = lambda: SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)
    calls = []
    node._place = lambda *a: calls.append("place") or {"executed": True}
    node._reset = lambda *a: calls.append("start")
    node.arm = SimpleNamespace(
        go_to_preset=lambda name, speed_scale: calls.append((name, speed_scale)) or went, last_error=last_error
    )
    return node, calls, EngineError


CTX = SimpleNamespace(progress=lambda *a, **k: None)


def test_place_here_ends_at_home_by_way_of_the_start():
    node, calls, _ = home_node(True)
    result = node._act("place_here", {"x": 0.8, "y": 0.0, "table_z": 0.2}, CTX)
    assert calls == ["place", "start", ("home", pytest.approx(0.9))]
    assert result == {"executed": True}


def test_no_way_home_is_still_placed():
    node, _, _ = home_node(False, "go_to_preset home: PLANNING_FAILED IK_FAIL")
    result = node._act("place_here", {"x": 0.8, "y": 0.0, "table_z": 0.2}, CTX)
    assert result["executed"] and "IK_FAIL" in result["not_home"]


def test_a_move_home_that_is_stopped_fails_the_place():
    """REVIEW_RULES C5: an arm goal that comes back aborted or rejected."""
    node, _, EngineError = home_node(False, "go_to_preset home: ABORTED unexpected contact")
    with pytest.raises(EngineError, match="STOPPED on the way home"):
        node._act("place_here", {"x": 0.8, "y": 0.0, "table_z": 0.2}, CTX)


def test_an_arm_taken_away_on_the_way_home_fails_the_place_and_does_not_ask_for_a_spot():
    """The container is down: "STOPPED" is what keeps _place_here from going back to the picker."""
    node, _, EngineError = home_node(True)
    node.arm.go_to_preset = Mock(side_effect=RuntimeError("control taken"))  # the harness's ArmError
    with pytest.raises(EngineError, match="STOPPED on the way home.*control taken"):
        node._act("place_here", {"x": 0.8, "y": 0.0, "table_z": 0.2}, CTX)


def test_a_level_carry_is_brought_back_before_home_whatever_the_return_mode():
    node, calls, _ = home_node(True)
    node.cfg["return_mode"] = "blended"
    node._act("place_here", {"x": 0.8, "y": 0.0, "table_z": 0.2}, CTX)
    assert calls == ["place", "start", ("home", pytest.approx(0.9))]
