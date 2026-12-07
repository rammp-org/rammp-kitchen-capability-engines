"""Offline tests of mock_fail_repeat (microwave/place_container's convention, applied here): in the mock, _execute()
cycles through MOCK_FAILURE_CYCLE[action_id] before ever letting a goal succeed, so a live UI run's every fail/retry
panel gets rehearsed, one press at a time, in the order a real run would meet them. No ROS or hardware: node._execute
and node._mock_outcome are loaded through `ast`, as test_fridge_ui_flow.py does for _ui_run.

    python3 -m pytest -q capabilities/fridge/test/test_mock_fail_repeat.py
"""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/fridge/fridge/node.py"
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
        self.updated_objects = []

    def checkpoint(self):
        pass

    def progress(self, action_id, pct, message="", pausable=True):
        self.progressed.append((pct, message, pausable))

    def update_object(self, instance_id, **fields):
        self.updated_objects.append((instance_id, fields))

    def cancelled(self):
        return False


@pytest.fixture
def scope():
    constants = SimpleNamespace(CLOSE_SPEED=0.5)
    base_drive = SimpleNamespace(SPEED_DEFAULT=0.03)
    return load(
        NODE,
        {"MOCK_FAILURE_CYCLE"},
        {"_execute", "_mock_outcome"},
        EngineError=EngineError,
        Cancelled=Cancelled,
        constants=constants,
        base_drive=base_drive,
    )


def node(scope, mock_fail_repeat=1):
    n = scope["Capability"]()
    n.mock = True
    n.cfg = {"allow_execute": True, "base_max_speed": 1.0, "mock_fail_repeat": mock_fail_repeat}
    n._mock_attempts = {}
    n.instance_id = "fridge_1"
    n.get_logger = Mock(return_value=Mock())
    return n


def run_open(n, ctx):
    return n._execute("open", {"execute": True}, ctx)


def run_close(n, ctx):
    return n._execute("close", {"execute": True}, ctx)


def test_cycles_through_every_open_failure_then_always_succeeds(scope):
    n, ctx = node(scope), FakeCtx()
    cycle = scope["MOCK_FAILURE_CYCLE"]["open"]
    for kind, message in cycle:
        with pytest.raises(EngineError) as raised:
            run_open(n, ctx)
        assert raised.value.error_code == kind
        if kind == "refused":
            assert message in str(raised.value)
    assert ctx.updated_objects == []  # no failure ever updates the object state
    # every entry has had its turn: the mock succeeds unconditionally
    result = run_open(n, ctx)
    assert result == {"executed": False, "mock": True}
    assert ctx.updated_objects == [("fridge_1", {"opened": True})]


def test_close_cycles_through_every_failure_then_succeeds(scope):
    n, ctx = node(scope), FakeCtx()
    for kind, _message in scope["MOCK_FAILURE_CYCLE"]["close"]:
        with pytest.raises(EngineError) as raised:
            run_close(n, ctx)
        assert raised.value.error_code == kind
    assert run_close(n, ctx) == {"executed": False, "mock": True}
    assert ctx.updated_objects == [("fridge_1", {"opened": False})]


def test_mock_dry_run_does_not_update_the_object_state(scope):
    """execute=False (a dry run, mocked just as a real one): nothing moved, so the object state is left alone --
    mirrors the real (non-mock) path's own `if execute:` gate."""
    n, ctx = node(scope, mock_fail_repeat=0), FakeCtx()
    assert n._execute("open", {"execute": False}, ctx) == {"executed": False, "mock": True}
    assert ctx.updated_objects == []


def test_repeat_2_fires_each_failure_twice_before_the_next(scope):
    n, ctx = node(scope, mock_fail_repeat=2), FakeCtx()
    cycle = scope["MOCK_FAILURE_CYCLE"]["open"]
    for kind, _message in cycle:
        for _ in range(2):
            with pytest.raises(EngineError) as raised:
                run_open(n, ctx)
            assert raised.value.error_code == kind
    assert run_open(n, ctx)["executed"] is False


def test_repeat_0_disables_the_cycle_and_always_succeeds(scope):
    n, ctx = node(scope, mock_fail_repeat=0), FakeCtx()
    assert run_open(n, ctx) == {"executed": False, "mock": True}
    assert run_close(n, ctx) == {"executed": False, "mock": True}


def test_counted_per_action_id_independently(scope):
    n, ctx = node(scope), FakeCtx()
    open_cycle = scope["MOCK_FAILURE_CYCLE"]["open"]
    close_cycle = scope["MOCK_FAILURE_CYCLE"]["close"]
    with pytest.raises(EngineError) as raised:
        run_open(n, ctx)
    assert raised.value.error_code == open_cycle[0][0]
    with pytest.raises(EngineError) as raised:
        run_close(n, ctx)
    assert raised.value.error_code == close_cycle[0][0]
    # open's own count advanced to 1 (next entry), unaffected by the close call in between
    with pytest.raises(EngineError) as raised:
        run_open(n, ctx)
    kind, message = open_cycle[1]
    assert raised.value.error_code == kind
    if kind == "refused":
        assert message in str(raised.value)


def test_refused_entries_say_the_arm_holds_where_it_is(scope):
    n, ctx = node(scope), FakeCtx()
    kind, message = scope["MOCK_FAILURE_CYCLE"]["open"][0]
    assert kind == "refused"
    with pytest.raises(EngineError) as raised:
        run_open(n, ctx)
    assert message in str(raised.value)
    assert "the arm holds where it is" in str(raised.value)
    assert raised.value.recoverable is True


def test_stopped_entries_use_the_generic_stopped_short_message(scope):
    n, ctx = node(scope), FakeCtx()
    cycle = scope["MOCK_FAILURE_CYCLE"]["open"]
    stopped_index = next(i for i, (kind, _m) in enumerate(cycle) if kind == "stopped")
    for _ in range(stopped_index):
        with pytest.raises(EngineError):
            run_open(n, ctx)
    with pytest.raises(EngineError) as raised:
        run_open(n, ctx)
    assert raised.value.error_code == "stopped"
    assert str(raised.value) == "the open stopped short -- the arm holds where it is"
    # the entry's own message never reaches the result/UI text for "stopped" -- only the log, as a real halt does
    _kind, message = cycle[stopped_index]
    assert message not in str(raised.value)


def test_holding_entry_text_says_so(scope):
    """An entry meant to look like a real failure that leaves the hand on the handle carries that in its own words
    (fridge's _ui_maybe_holding keys off this text for "refused", and off the error_code alone for "stopped")."""
    cycle = scope["MOCK_FAILURE_CYCLE"]["open"]
    holding = [m for k, m in cycle if k == "refused" and ("on the handle" in m or "holding the handle" in m)]
    assert holding, "expected at least one refused entry whose text says the hand is on the handle"
