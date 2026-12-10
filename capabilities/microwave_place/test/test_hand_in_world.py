"""What the hand holds, told to the orchestrator's world state as a run's phases say it (_HandCtx): grab_container and
box_opening refuse while `gripper.holding` is set, so a take-out must set it and a place must clear it. No ROS or
hardware: _HandCtx and Capability._hand_ctx are loaded through `ast`.

    python3 -m pytest -q capabilities/microwave_place/test/test_hand_in_world.py
"""

import ast
from pathlib import Path

import pytest

NODE = Path(__file__).resolve().parents[1] / "microwave_place" / "microwave_place_node.py"


def load():
    tree = ast.parse(NODE.read_text())
    names = {"HELD", "MOCK_HAND"}
    body = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets)]
    body.append(next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_HandCtx"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_hand_ctx"]
    body.append(cls)
    scope = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(NODE), "exec"), scope)
    return scope


class Ctx:
    def __init__(self):
        self.phases, self.writes = [], []

    def progress(self, phase, *args, **kwargs):
        self.phases.append(phase)

    def write_world_state(self, **updates):
        self.writes.append(updates)
        return True


def node(scope, mock=False, orchestrated=True, allow_execute=True):
    n = scope["Capability"]()
    n.mock, n.orchestrated, n.instance_id, n.cfg = (
        mock,
        orchestrated,
        "food_container_1",
        {"allow_execute": allow_execute},
    )
    return n


def run(ctx, phases):
    for phase in phases:
        ctx.progress(phase, 0.0)


HELD = {"gripper": {"holding": "food_container_1"}}
EMPTY = {"gripper": {"holding": None}}


def test_a_take_out_holds_from_the_lift():
    scope, ctx = load(), Ctx()
    hand = node(scope)._hand_ctx({"execute": True}, ctx)
    run(hand, ["approach", "reach", "close"])
    assert ctx.writes == []  # closing: not yet known to hold
    run(hand, ["lift", "retract", "return"])
    assert ctx.writes == [HELD]
    assert ctx.phases == ["approach", "reach", "close", "lift", "retract", "return"]  # every phase still reported


def test_a_place_is_empty_from_the_phase_after_the_gripper_opened():
    scope, ctx = load(), Ctx()
    hand = node(scope)._hand_ctx({"execute": True}, ctx)
    run(hand, ["approach", "lower", "open"])
    assert ctx.writes == []  # opening: a gripper that stays closed raises before the next phase
    run(hand, ["tilt", "back-out"])
    assert ctx.writes == [EMPTY]  # once


def test_a_back_out_without_an_open_phase_is_empty_too():
    scope, ctx = load(), Ctx()
    run(node(scope)._hand_ctx({"execute": True}, ctx), ["release-brim", "back-out"])
    assert ctx.writes == [EMPTY]


@pytest.mark.parametrize(
    "params, settings",
    [
        ({"execute": False}, {}),  # a dry run moves nothing
        ({}, {}),
        ({"execute": True}, {"allow_execute": False}),  # runs as a dry run
        ({"execute": True}, {"orchestrated": False}),  # standalone: no world state to tell
    ],
)
def test_a_run_that_moves_nothing_or_has_no_orchestrator_writes_nothing(params, settings):
    scope, ctx = load(), Ctx()
    hand = node(scope, **settings)._hand_ctx(params, ctx)
    assert hand is ctx
    run(hand, ["close", "lift", "open", "back-out"])
    assert ctx.writes == []


def test_the_mock_leaves_the_hand_as_the_real_action_would():
    scope = load()
    for action_id, held in scope["MOCK_HAND"].items():
        ctx = Ctx()
        hand = node(scope, mock=True)._hand_ctx({"execute": True}, ctx)
        hand.progress(action_id, 100.0, "mock: nothing planned or moved")  # the mock's one call, on success only
        assert ctx.writes == [HELD if held else EMPTY]


def test_the_wrapped_ctx_passes_everything_else_through():
    scope, ctx = load(), Ctx()
    ctx.checkpoint = lambda: "checked"
    assert node(scope)._hand_ctx({"execute": True}, ctx).checkpoint() == "checked"
