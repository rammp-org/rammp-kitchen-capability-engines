"""Offline tests of mock_fail_repeat (microwave/place_container/fridge's convention, applied here): in the mock,
_execute_behavior() cycles through MOCK_FAILURE_CYCLE[action_id] before ever letting a goal succeed, so a live UI
run's every fail/retry panel gets rehearsed, one press at a time, in the order a real run would meet them. No ROS or
hardware: node._execute_behavior and node._mock_outcome are loaded through `ast`, as test_microwave_place_ui_flow.py
does for _ui_run.

    python3 -m pytest -q capabilities/microwave_place/test/test_mock_fail_repeat.py
"""

import ast
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/microwave_place/microwave_place/microwave_place_node.py"
sys.path.insert(0, str(ROOT / "shared/capability_ui"))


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

    def progress(self, action_id, pct, message="", pausable=True):
        self.progressed.append((pct, message, pausable))

    def cancelled(self):
        return False


@pytest.fixture
def scope():
    return load(
        NODE,
        {"MOCK_FAILURE_CYCLE", "UI_RETRYABLE"},
        {"_execute_behavior", "_mock_outcome"},
        EngineError=EngineError,
        Cancelled=Cancelled,
    )


def node(scope, mock_fail_repeat=1):
    n = scope["Capability"]()
    n.mock = True
    n.cfg = {"allow_execute": True, "mock_fail_repeat": mock_fail_repeat}
    n._mock_attempts = {}
    n.get_logger = Mock(return_value=Mock())
    return n


def run_place(n, ctx):
    return n._execute_behavior("place", {"execute": True}, ctx)


def run_take_out(n, ctx):
    return n._execute_behavior("take_out", {"execute": True}, ctx)


def test_cycles_through_every_place_failure_then_always_succeeds(scope):
    n, ctx = node(scope), FakeCtx()
    cycle = scope["MOCK_FAILURE_CYCLE"]["place"]
    for code, message in cycle:
        with pytest.raises(EngineError) as raised:
            run_place(n, ctx)
        assert raised.value.error_code == code
        assert message in str(raised.value)
    # every entry has had its turn: the mock succeeds unconditionally
    assert run_place(n, ctx) == {"executed": False, "mock": True}


def test_take_out_cycles_through_every_failure_then_succeeds(scope):
    n, ctx = node(scope), FakeCtx()
    for code, message in scope["MOCK_FAILURE_CYCLE"]["take_out"]:
        with pytest.raises(EngineError) as raised:
            run_take_out(n, ctx)
        assert raised.value.error_code == code
        assert message in str(raised.value)
    assert run_take_out(n, ctx) == {"executed": False, "mock": True}


def test_repeat_2_fires_each_failure_twice_before_the_next(scope):
    n, ctx = node(scope, mock_fail_repeat=2), FakeCtx()
    cycle = scope["MOCK_FAILURE_CYCLE"]["place"]
    for code, _message in cycle:
        for _ in range(2):
            with pytest.raises(EngineError) as raised:
                run_place(n, ctx)
            assert raised.value.error_code == code
    assert run_place(n, ctx)["executed"] is False


def test_repeat_0_disables_the_cycle_and_always_succeeds(scope):
    n, ctx = node(scope, mock_fail_repeat=0), FakeCtx()
    assert run_place(n, ctx) == {"executed": False, "mock": True}
    assert run_take_out(n, ctx) == {"executed": False, "mock": True}


def test_counted_per_action_id_independently(scope):
    n, ctx = node(scope), FakeCtx()
    place_cycle = scope["MOCK_FAILURE_CYCLE"]["place"]
    take_out_cycle = scope["MOCK_FAILURE_CYCLE"]["take_out"]
    with pytest.raises(EngineError) as raised:
        run_place(n, ctx)
    assert raised.value.error_code == place_cycle[0][0]
    with pytest.raises(EngineError) as raised:
        run_take_out(n, ctx)
    assert raised.value.error_code == take_out_cycle[0][0]
    # place's own count advanced to 1 (next entry), unaffected by the take_out call in between
    with pytest.raises(EngineError) as raised:
        run_place(n, ctx)
    code, message = place_cycle[1]
    assert raised.value.error_code == code
    assert message in str(raised.value)


def test_only_what_stopped_the_arm_is_not_retryable(scope):
    cycle = scope["MOCK_FAILURE_CYCLE"]["place"] + scope["MOCK_FAILURE_CYCLE"]["take_out"]
    for code, message in cycle:
        assert (code == "stopped") == message.startswith("STOPPED")
        assert (code in scope["UI_RETRYABLE"]) == (code != "stopped")


def test_stopped_entries_are_not_retryable_by_message_prefix(scope):
    """_ui_run's own retry check is `error.recoverable and error.error_code in UI_RETRYABLE and not
    message.startswith("STOPPED")` -- confirm the cycle actually has both kinds, and that each "STOPPED" entry's
    message really starts with it (so a live run would correctly refuse the retry offer)."""
    cycle = scope["MOCK_FAILURE_CYCLE"]["place"]
    stopped = [m for _c, m in cycle if m.startswith("STOPPED")]
    not_stopped = [m for _c, m in cycle if not m.startswith("STOPPED")]
    assert stopped, "expected at least one STOPPED (arm-already-moved, non-retryable) entry"
    assert not_stopped, "expected at least one pre-motion (retryable) entry"


def test_recoverable_only_where_a_retry_can_succeed(scope):
    n, ctx = node(scope), FakeCtx()
    for code, _message in scope["MOCK_FAILURE_CYCLE"]["place"]:
        with pytest.raises(EngineError) as raised:
            run_place(n, ctx)
        assert raised.value.recoverable is (code != "stopped")


def test_progress_is_a_fraction(scope):
    n, ctx = node(scope, mock_fail_repeat=0), FakeCtx()
    run_place(n, ctx)
    assert [pct for pct, _, _ in ctx.progressed] == [1.0]
