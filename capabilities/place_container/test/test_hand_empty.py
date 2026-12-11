"""A place tells the orchestrator's world state the hand is empty as it lets go: grab_container wrote
`gripper.holding` and refuses a further grab (box_opening too) while it is set. No ROS or hardware: the node's
methods are loaded through `ast`.

    python3 -m pytest -q capabilities/place_container/test/test_hand_empty.py
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

NODE = Path(__file__).resolve().parents[1] / "place_container" / "node.py"
EMPTY = {"gripper": {"holding": None}}


def load(methods, **scope):
    tree = ast.parse(NODE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(NODE), "exec"), scope)
    return scope["Capability"]


class Ctx:
    def __init__(self):
        self.writes, self.taken = [], True

    def write_world_state(self, **updates):
        self.writes.append(updates)
        return self.taken


@pytest.mark.parametrize("orchestrated, writes", [(True, [EMPTY]), (False, [])])
def test_hand_empty_clears_holding_only_with_an_orchestrator(orchestrated, writes):
    node, ctx = load({"_hand_empty"})(), Ctx()
    node.orchestrated = orchestrated
    node._hand_empty(ctx)
    assert ctx.writes == writes


@pytest.mark.parametrize(
    "action_id, writes", [("place", [EMPTY]), ("place_here", [EMPTY]), ("mark", []), ("retreat", []), ("reset", [])]
)
def test_only_a_mock_place_leaves_the_hand_empty(action_id, writes):
    node, ctx = load({"_act", "_hand_empty"})(), Ctx()
    node.mock, node.orchestrated, node.cfg = True, True, {"allow_execute": True}
    node._mock = lambda action_id, params, ctx: {"executed": False, "mock": True}
    assert node._act(action_id, {}, ctx) == {"executed": False, "mock": True}
    assert ctx.writes == writes


def test_a_mock_place_that_fails_leaves_holding_as_it_was():
    node, ctx = load({"_act", "_hand_empty"})(), Ctx()
    node.mock, node.orchestrated, node.cfg = True, True, {"allow_execute": True}

    def refused(action_id, params, ctx):
        raise RuntimeError("mock: a failure at 'lower'")

    node._mock = refused
    with pytest.raises(RuntimeError):
        node._act("place", {}, ctx)
    assert ctx.writes == []


def test_the_real_place_clears_holding_right_after_letting_go():
    """In _lower_and_let_go's source: _hand_empty comes straight after lower.let_go, before any return motion (a run
    that stops on its way back has still let go)."""
    source = NODE.read_text()
    at = source.index("lower.let_go(self.arm, rec, log)")
    assert source[at:].split("\n")[1].strip() == "self._hand_empty(ctx)"


def test_a_write_the_orchestrator_refuses_is_logged():
    node, ctx, warnings = load({"_hand_empty"})(), Ctx(), []
    node.orchestrated, ctx.taken = True, False
    node.get_logger = lambda: SimpleNamespace(warning=warnings.append)
    node._hand_empty(ctx)
    assert ctx.writes == [EMPTY] and len(warnings) == 1 and "gripper.holding" in warnings[0]
