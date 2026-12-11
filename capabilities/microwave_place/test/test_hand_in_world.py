"""What the hand holds, told to the orchestrator's world state as a run's phases say it (_HandCtx): grab_container and
box_opening refuse while `gripper.holding` is set, so a take-out must set it and a place must clear it. No ROS or
hardware: _HandCtx and Capability._hand_ctx are loaded through `ast`.

    python3 -m pytest -q capabilities/microwave_place/test/test_hand_in_world.py
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

NODE = Path(__file__).resolve().parents[1] / "microwave_place" / "microwave_place_node.py"


def load():
    tree = ast.parse(NODE.read_text())
    names = {"HELD", "HELD_CLASSES", "MOCK_HAND"}
    body = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets)]
    body.append(next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_HandCtx"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("_hand_ctx", "_held_name")]
    body.append(cls)
    scope = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(NODE), "exec"), scope)
    return scope


class Ctx:
    def __init__(self):
        self.phases, self.writes, self.taken = [], [], True

    def progress(self, phase, *args, **kwargs):
        self.phases.append(phase)

    def write_world_state(self, **updates):
        self.writes.append(updates)
        return self.taken


WORLD = {
    "objects": {
        "microwave_1": {"perception_class": "microwave", "last_seen": 50.0},
        "food_container_1": {"perception_class": "food container", "last_seen": 10.0},
    }
}


def node(scope, mock=False, orchestrated=True, allow_execute=True, world=WORLD, instance_id="food_container_1"):
    n = scope["Capability"]()
    n.mock, n.orchestrated, n.cfg = mock, orchestrated, {"allow_execute": allow_execute}
    n.instance_id, n.world_state_snapshot, n.warnings = instance_id, world, []
    n.get_logger = lambda: SimpleNamespace(warning=n.warnings.append)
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


def test_a_close_that_no_lift_follows_holds_at_once():
    scope, ctx = load(), Ctx()
    hand = node(scope)._hand_ctx({"execute": True}, ctx)
    run(hand, ["reach", "close"])
    hand.hand_closed()  # manual_pick.pick_close, as close_on_brim returns (manual_pick_lift_m 0: no lift phase)
    assert ctx.writes == [HELD]
    run(hand, ["lift"])
    assert ctx.writes == [HELD]  # said once


def test_a_write_the_orchestrator_refuses_is_logged_and_tried_again_at_the_next_phase():
    scope, ctx = load(), Ctx()
    n = node(scope)
    hand = n._hand_ctx({"execute": True}, ctx)
    ctx.taken = False
    run(hand, ["close", "lift"])
    assert ctx.writes == [HELD] and len(n.warnings) == 1 and "gripper.holding" in n.warnings[0]
    run(hand, ["lift", "lift"])  # the same phase reported again: no new try (each waits on the orchestrator)
    assert ctx.writes == [HELD]
    ctx.taken = True
    run(hand, ["retract", "return"])
    assert ctx.writes == [HELD, HELD] and len(n.warnings) == 1  # taken at the next phase, then said once


def test_state_the_node_sets_on_its_ctx_lands_on_the_wrapped_one():
    """The node keeps a run's state on the ctx it made (_PhaseCtx: dock_press, phase) and is handed this wrapper:
    a value set here and read there (or the other way) must be the same one."""
    scope, ctx = load(), Ctx()
    hand = node(scope)._hand_ctx({"execute": True}, ctx)
    ctx.dock_press = 12.5
    hand.dock_press = None
    assert ctx.dock_press is None and "dock_press" not in vars(hand)
    ctx.dock_press = 13.0  # a later tap, recorded by the wrapped ctx
    assert hand.dock_press == 13.0


@pytest.mark.parametrize(
    "instance_id, world, held",
    [
        (
            "food_container_2",
            {"objects": {"food_container_2": {"perception_class": "food_container"}}},
            "food_container_2",
        ),
        ("microwave_1", WORLD, "food_container_1"),  # tapped on the microwave: the container the world state holds
        (
            "microwave_1",
            {
                "objects": {
                    **WORLD["objects"],
                    "food_container_7": {"perception_class": "food_container", "last_seen": 90},
                }
            },
            "food_container_7",  # of several, the one seen last
        ),
        ("microwave_1", {"objects": {"microwave_1": {"perception_class": "microwave"}}}, "tupperware"),
        ("", {}, "tupperware"),  # a direct goal: no selection, no world state
    ],
)
def test_holding_names_a_container_the_orchestrator_knows(instance_id, world, held):
    scope = load()
    assert node(scope, world=world, instance_id=instance_id)._held_name() == held
