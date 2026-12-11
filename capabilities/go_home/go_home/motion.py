"""Going home and the gripper. No ROS here: node.py hands in self.arm."""

from capability_ui import explain, failure_text

OPEN_AT = 0.10  # the gripper counts as open at or below this (0 open .. 1 closed)


class HomeFailed(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _failed(what, arm):
    """`what`, then the arm's own error in plain words."""
    reason, todo = explain(arm.last_error) if arm.last_error else ("", None)
    return failure_text(what, reason, todo)


def go_home(arm, speed_scale):
    """The gripper is left as it is."""
    if not arm.go_to_preset("home", speed_scale=speed_scale):
        raise HomeFailed("home_failed", _failed("The arm couldn't get home", arm))


def home_news(world):
    """What to write to the world state once home, `world` being the orchestrator's: that the arm is
    normal again, if a task left it in error and the hand is empty. With something still in the hand
    (a lid on its box, say) the error stands."""
    arm = (world.get("system_status") or {}).get("arm") or {}
    holding = (world.get("gripper") or {}).get("holding")
    if arm.get("state") != "error" or holding:
        return {}
    return {"system_status": {"arm": {"state": "normal"}}}


def open_gripper(arm):
    if not arm.gripper(0.0):
        raise HomeFailed("gripper_failed", _failed("The gripper didn't respond", arm))
    if arm.gripper_state().position > OPEN_AT:
        raise HomeFailed(
            "gripper_not_open", "The gripper didn't open. Check that nothing is blocking it."
        )


def close_gripper(arm):
    """Until the fingers stop: shut, or on what is between them."""
    if not arm.gripper(1.0):
        raise HomeFailed("gripper_failed", _failed("The gripper didn't respond", arm))
