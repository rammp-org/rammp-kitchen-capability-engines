import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from go_home.motion import (  # noqa: E402
    HomeFailed,
    close_gripper,
    go_home,
    home_news,
    open_gripper,
)


class Arm:
    last_error = "why"

    def __init__(self, home=True, grip=True, position=0.02):
        self.calls, self.home, self.grip, self.position = [], home, grip, position

    def go_to_preset(self, name, speed_scale):
        self.calls.append((name, speed_scale))
        return self.home

    def gripper(self, position):
        self.calls.append(("gripper", position))
        return self.grip

    def gripper_state(self):
        return SimpleNamespace(position=self.position)


def test_home_leaves_the_gripper_alone():
    arm = Arm()
    go_home(arm, 0.2)
    assert arm.calls == [("home", 0.2)]


def test_a_failed_home_fails():
    arm = Arm(home=False)
    with pytest.raises(HomeFailed, match="Why") as error:
        go_home(arm, 0.2)
    assert error.value.code == "home_failed" and len(arm.calls) == 1


@pytest.mark.parametrize(
    "arm, code",
    [(Arm(grip=False), "gripper_failed"), (Arm(position=0.8), "gripper_not_open")],
)
def test_a_gripper_that_does_not_open_fails(arm, code):
    with pytest.raises(HomeFailed) as error:
        open_gripper(arm)
    assert error.value.code == code


@pytest.mark.parametrize("act, target", [(open_gripper, 0.0), (close_gripper, 1.0)])
def test_the_gripper_alone_never_moves_the_arm(act, target):
    arm = Arm()
    act(arm)
    assert arm.calls == [("gripper", target)]


def test_closing_on_something_is_not_a_failure():
    close_gripper(Arm(position=0.4))


@pytest.mark.parametrize("act", [open_gripper, close_gripper])
def test_a_refused_gripper_fails(act):
    with pytest.raises(HomeFailed, match="Why"):
        act(Arm(grip=False))


ERROR = {"arm": {"state": "error", "error_code": "arm_holds"}}


@pytest.mark.parametrize(
    "world, news",
    [
        ({}, {}),
        ({"system_status": {}, "gripper": {"holding": None}}, {}),
        ({"system_status": {"arm": {"state": "normal"}}}, {}),
        ({"system_status": ERROR, "gripper": {"holding": "box_1:lid"}}, {}),
        (
            {"system_status": ERROR, "gripper": {"holding": None}},
            {"system_status": {"arm": {"state": "normal"}}},
        ),
    ],
)
def test_home_ends_an_arm_error_only_with_an_empty_hand(world, news):
    assert home_news(world) == news
