"""Offline tests of mock_fail_repeat (box_opening's own convention, applied here): in the mock, execute() cycles
through MOCK_FAILURE_CYCLE[action_id] before ever letting a goal succeed, so a live UI run's every wait/fail/retry
panel gets rehearsed, one press at a time, in the order a real run would meet them. No ROS or hardware: node.execute
and node._mock_outcome are loaded through `ast`, as test_ui_flow.py does for _ui_run.

    python3 -m pytest -q capabilities/microwave/test/test_mock_fail_repeat.py
"""

import ast
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
NODE = ROOT / "capabilities/microwave/microwave/node.py"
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


class FakeRefused(Exception):
    pass


class FakeCtx:
    def __init__(self):
        self.progressed = []
        self.updated = []

    def checkpoint(self):
        pass

    def progress(self, action_id, pct, message, pausable=True):
        self.progressed.append((pct, message, pausable))

    def cancelled(self):
        return False

    def update_object(self, instance_id, **fields):
        self.updated.append((instance_id, fields))


@pytest.fixture
def scope():
    dc = Mock(Refused=FakeRefused, RUNS_DIR=Path("/tmp"))
    open_door = Mock()
    open_door.run.return_value = True
    open_door.close_view_step.return_value = ""
    close_door = Mock(CLOSE_DEFAULTS={})
    close_door.run.return_value = True
    close_door.holding_now.return_value = (False, "an empty hand")
    return load(
        NODE,
        {"UI_ACTIONS", "MOCK_FAILURE_CYCLE"},
        {"execute", "_mock_outcome", "_say"},
        EngineError=EngineError,
        Cancelled=Cancelled,
        dc=dc,
        open_door=open_door,
        close_door=close_door,
    )


def node(scope, mock_fail_repeat=1, allow_execute=True):
    n = scope["Capability"]()
    n.mock = True
    n.instance_id = "obj"
    n.cfg = {"allow_execute": allow_execute, "mock_fail_repeat": mock_fail_repeat}
    n._mock_attempts = {}
    n._fk = Mock()  # the arm model close_door plans on
    n._contact = Mock()  # the driver's contact thresholds: nothing to ask in the mock
    n._said = []
    n.get_logger = Mock(return_value=Mock())
    n.arm = Mock()
    n.world_state_snapshot = {}  # the orchestrator's world state at the last activate (CapabilityEngine's)
    return n


def run_open(n, ctx):
    return n.execute("open", {"execute": True, "push_open": True}, ctx)


def run_close(n, ctx):
    return n.execute("close", {"execute": True}, ctx)


def test_cycles_through_every_open_failure_then_always_succeeds(scope):
    n, ctx = node(scope), FakeCtx()
    cycle = scope["MOCK_FAILURE_CYCLE"]["open"]
    for _holding, message in cycle:
        with pytest.raises(EngineError) as raised:
            run_open(n, ctx)
        assert raised.value.error_code == "refused"
        assert message in str(raised.value)
    # every entry has had its turn: the mock succeeds unconditionally, without asking the (stubbed) real planner
    result = run_open(n, ctx)
    assert result["executed"] is True
    scope["open_door"].run.assert_not_called()


def test_holding_entries_mark_the_hand_on_the_handle(scope):
    n, ctx = node(scope), FakeCtx()
    cycle = scope["MOCK_FAILURE_CYCLE"]["open"]
    holding_index = next(i for i, (holding, _m) in enumerate(cycle) if holding)
    for _ in range(holding_index):
        with pytest.raises(EngineError):
            run_open(n, ctx)
    with pytest.raises(EngineError) as raised:
        run_open(n, ctx)
    assert "still holding the handle" in str(raised.value)
    assert n._holding_handle is True


def test_repeat_2_fires_each_failure_twice_before_the_next(scope):
    n, ctx = node(scope, mock_fail_repeat=2), FakeCtx()
    cycle = scope["MOCK_FAILURE_CYCLE"]["open"]
    for _holding, message in cycle:
        for _ in range(2):
            with pytest.raises(EngineError) as raised:
                run_open(n, ctx)
            assert message in str(raised.value)
    assert run_open(n, ctx)["executed"] is True


def test_counted_per_action_id_independently(scope):
    n, ctx = node(scope), FakeCtx()
    open_cycle = scope["MOCK_FAILURE_CYCLE"]["open"]
    close_cycle = scope["MOCK_FAILURE_CYCLE"]["close"]
    with pytest.raises(EngineError) as raised:
        run_open(n, ctx)
    assert open_cycle[0][1] in str(raised.value)
    with pytest.raises(EngineError) as raised:
        run_close(n, ctx)
    assert close_cycle[0][1] in n._said
    # open's own count advanced to 1 (next entry), unaffected by the close call in between
    with pytest.raises(EngineError) as raised:
        run_open(n, ctx)
    assert open_cycle[1][1] in str(raised.value)


def test_repeat_0_disables_the_cycle_and_runs_the_real_planner(scope):
    n, ctx = node(scope, mock_fail_repeat=0), FakeCtx()
    assert run_open(n, ctx)["executed"] is True
    scope["open_door"].run.assert_called_once()  # no cycling, no forced success: the real (stubbed) planner ran
    assert run_close(n, ctx)["executed"] is True
    scope["close_door"].run.assert_called_once()


def test_close_failures_are_said_not_raised_as_refused(scope):
    n, ctx = node(scope), FakeCtx()
    message = scope["MOCK_FAILURE_CYCLE"]["close"][0][1]
    with pytest.raises(EngineError) as raised:
        run_close(n, ctx)
    assert raised.value.error_code == "stopped"
    assert message in n._said
    assert message not in str(raised.value)  # "stopped" names the generic stopped-short text, not the said() line


def test_close_cycles_through_every_failure_then_succeeds_without_the_real_planner(scope):
    n, ctx = node(scope), FakeCtx()
    for _holding, message in scope["MOCK_FAILURE_CYCLE"]["close"]:
        with pytest.raises(EngineError) as raised:
            run_close(n, ctx)
        assert raised.value.error_code == "stopped"
        assert message in n._said
    assert run_close(n, ctx)["executed"] is True
    scope["close_door"].run.assert_not_called()
