"""Going home and the gripper. No ROS here: node.py hands in self.arm."""

OPEN_AT = 0.10  # the gripper counts as open at or below this (0 open .. 1 closed)


class HomeFailed(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def go_home(arm, speed_scale):
    """The gripper is left as it is."""
    if not arm.go_to_preset("home", speed_scale=speed_scale):
        raise HomeFailed("home_failed", f"The arm did not get home. {arm.last_error or ''}".strip())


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
        raise HomeFailed(
            "gripper_failed", f"The gripper was refused. {arm.last_error or ''}".strip()
        )
    if arm.gripper_state().position > OPEN_AT:
        raise HomeFailed("gripper_not_open", "The gripper did not open.")


def close_gripper(arm):
    """Until the fingers stop: shut, or on what is between them."""
    if not arm.gripper(1.0):
        raise HomeFailed(
            "gripper_failed", f"The gripper was refused. {arm.last_error or ''}".strip()
        )
