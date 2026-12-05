"""The planner receives task-owned boxes, and even cancelled actions clear them."""

import time
from unittest.mock import Mock

import pytest

from fridge_hook._door.common import Refused, door_in_curobo
from fridge_hook.planning import StartNotClear
from fridge_hook.world import PlannerWorld, chair_stand_in


def assert_clear(call, before):
    assert call.args == ([],)
    assert call.kwargs["even_if_cancelled"] is True
    assert before + 3.0 <= call.kwargs["deadline"] <= time.monotonic() + 3.0


def test_planner_world_sends_prefixed_boxes_and_preserves_local_names():
    arm = Mock()
    arm.set_obstacles.return_value = True, ""
    chair = chair_stand_in(0.381)
    world = PlannerWorld(arm, extra=[chair])
    world.on_push = Mock()
    deadline = time.monotonic() + 5.0

    world.push([], "start", deadline=deadline)
    world.push([], "start again", deadline=deadline)
    arm.set_obstacles.assert_called_once_with([dict(chair, name="fridge_hook_chair_stand_in")], deadline=deadline)
    world.on_push.assert_called_once_with([chair], "start")

    before = time.monotonic()
    world.clear()
    assert_clear(arm.set_obstacles.call_args, before)


def test_prefixed_collision_names_preserve_the_fridge_only_classification():
    both = StartNotClear("[start collides with fridge_hook_m1_door (29 mm), person/lap (4 mm)]")
    fridge = StartNotClear("[start collides with fridge_hook_m1_door (29 mm), fridge_hook_handle (4 mm)]")
    assert not both.only_fridge()
    assert fridge.only_fridge()


@pytest.mark.parametrize("reply", [(True, ""), (False, "invalid dimensions")])
def test_door_context_yields_planner_acceptance_and_clears_on_exit(reply):
    arm = Mock()
    arm.set_obstacles.side_effect = [reply, (True, "")]
    boxes = [("door panel", [1, 2, 3], [0.1, 0.2, 0.3], 0)]
    before = time.monotonic()

    with door_in_curobo(arm, boxes, "approach") as accepted:
        assert accepted is reply[0]
        arm.set_obstacles.assert_called_once_with(
            [
                {
                    "name": "fridge_hook_door_model_door_panel",
                    "position": [1.0, 2.0, 3.0],
                    "dims": [0.23, 0.43, 0.63],
                    "rpy_deg": [0.0, 0.0, 0.0],
                }
            ]
        )

    assert_clear(arm.set_obstacles.call_args, before)


def test_door_context_clears_an_unanswered_update():
    arm = Mock()
    arm.set_obstacles.side_effect = [Refused("no planner reply"), (True, "")]
    before = time.monotonic()

    with pytest.raises(Refused, match="no planner reply"), door_in_curobo(arm, [], "approach"):
        pytest.fail("the update did not return")

    assert arm.set_obstacles.call_count == 2
    assert_clear(arm.set_obstacles.call_args, before)


def test_box_budget_accounts_for_boot_world_and_layers(tmp_path):
    (tmp_path / "planner.yaml").write_text(
        "world: world.yaml\nlayers: [seat.yaml]\nplanner: {collision_cache_obb: 5}\n"
    )
    (tmp_path / "world.yaml").write_text("layers: [floor.yaml]\nobstacles: [{name: stand}]\n")
    (tmp_path / "floor.yaml").write_text("obstacles: [{name: floor}]\n")
    (tmp_path / "seat.yaml").write_text("obstacles: [{name: seat}]\n")
    arm = Mock()
    arm.set_obstacles.side_effect = [(False, "invalid dimensions"), (True, "")]
    invalid = dict(chair_stand_in(0.381), name="room_bad", dims=[0, 1, 1])
    world = PlannerWorld(arm, extra=[invalid], sweep_config=tmp_path / "planner.yaml")
    assert world._box_budget()["reserved"] == 3
    panel = dict(chair_stand_in(0.381), name="panel")
    handle = dict(panel, name="handle")

    with pytest.raises(Refused, match="invalid dimensions"):
        world.push([panel, handle], "over budget")
    assert arm.set_obstacles.call_args.args[0][0] == dict(invalid, name="fridge_hook_room_bad")
    assert world.loaded is None

    before = time.monotonic()
    world.clear()
    assert_clear(arm.set_obstacles.call_args, before)
