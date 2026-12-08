"""The planner receives task-owned boxes, and even cancelled actions clear them."""

import time
from unittest.mock import Mock

import pytest
from capability_engine.driver_state import Refused as ArmRefused

from fridge_hook._door.common import Refused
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


def test_planner_world_refuses_when_the_planner_does_not_answer():
    arm = Mock()
    arm.set_obstacles.side_effect = ArmRefused("update_scene: no answer in 5 s")
    world = PlannerWorld(arm)
    with pytest.raises(Refused, match="no answer"):
        world.push([], "start")
    arm.set_obstacles.side_effect = None
    arm.set_obstacles.return_value = True, ""
    before = time.monotonic()
    world.clear()  # the unanswered request may still land
    assert_clear(arm.set_obstacles.call_args, before)


def test_prefixed_collision_names_preserve_the_fridge_only_classification():
    both = StartNotClear("[start collides with fridge_hook_m1_door (29 mm), person/lap (4 mm)]")
    fridge = StartNotClear("[start collides with fridge_hook_m1_door (29 mm), fridge_hook_handle (4 mm)]")
    assert not both.only_fridge()
    assert fridge.only_fridge()


def test_a_bad_box_reaches_the_planner_and_a_refusal_forgets_the_held_boxes():
    arm = Mock()
    panel = dict(chair_stand_in(0.381), name="panel")
    bad = dict(panel, name="handle", dims=[0, 1, 1])
    arm.set_obstacles.side_effect = [(True, ""), (False, "invalid dimensions"), (True, "")]
    world = PlannerWorld(arm)
    world.push([panel], "first")

    with pytest.raises(Refused, match="invalid dimensions"):
        world.push([panel, bad], "bad")
    assert arm.set_obstacles.call_args.args[0][1] == dict(bad, name="fridge_hook_handle")
    world.push([panel], "first again")  # a failed update may leave the planner's world unknown: sent again
    assert arm.set_obstacles.call_count == 3


def test_an_unanswered_update_is_sent_again():
    """A timed-out update may have landed: the next request for the old boxes must not be skipped (hook fallback)."""
    arm = Mock()
    full = dict(chair_stand_in(0.381), name="panel")
    window = dict(full, name="panel_window")
    arm.set_obstacles.side_effect = [(True, ""), Refused("no planner reply"), (True, "")]
    world = PlannerWorld(arm)
    world.push([full], "full")

    with pytest.raises(Refused, match="no planner reply"):
        world.push([window], "hand window")
    world.push([full], "fallback")
    assert arm.set_obstacles.call_count == 3
    assert arm.set_obstacles.call_args.args[0] == [dict(full, name="fridge_hook_panel")]
    assert world.loaded == [full]
