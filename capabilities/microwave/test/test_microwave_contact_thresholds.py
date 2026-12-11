"""Offline tests of when the node raises the arm driver's contact thresholds and when the default comes back
(door_common.contact): the open from just before the gripper closes on the handle until it lets go, the close for its
streamed push, and the default again however the action ends. No ROS or hardware: node.execute is loaded through
`ast`, as test_mock_fail_repeat.py does.

    python3 -m pytest -q capabilities/microwave/test/test_microwave_contact_thresholds.py
"""

from collections import defaultdict
from unittest.mock import Mock, call

import pytest
from test_mock_fail_repeat import NODE, EngineError, FakeCtx, FakeRefused, load

OPEN = [16.0, 16.0, 12.0, 12.0, 7.0, 7.0, 4.0]
CLOSE = [16.0, 16.0, 12.0, 12.0, 6.5, 6.5, 4.0]


@pytest.fixture
def real():
    """A node on the real arm (mock off), its open_door / close_door stubbed: (node, open_door, close_door)."""
    open_door, close_door = Mock(), Mock(CLOSE_DEFAULTS={})
    open_door.run.return_value = close_door.run.return_value = True
    open_door.close_view_step.return_value = ""
    close_door.holding_now.return_value = (False, "an empty hand")
    scope = load(
        NODE,
        {"UI_ACTIONS", "MOCK_FAILURE_CYCLE"},
        {"execute", "_mock_outcome", "_before_grasp", "_save_chair_pose"},
        EngineError=EngineError,
        Cancelled=type("Cancelled", (Exception,), {}),
        dc=Mock(Refused=FakeRefused),
        open_door=open_door,
        close_door=close_door,
        WristCamera=Mock(),
        rammp_arm=Mock(),
    )
    n = scope["Capability"]()
    n.mock = False
    n.instance_id = "obj"
    n.cfg = defaultdict(str, allow_execute=True, open_contact_thresholds=OPEN, close_contact_thresholds=CLOSE)
    n._fk = Mock()
    n._close_door_now = Mock(return_value={})  # the close's door, from the world state (node._door_now)
    n._wrist_front = Mock(side_effect=lambda ctx, door: door)  # the wrist camera's look at the front (none here)
    n.sam3 = None  # the SAM 3 client the node makes in __init__ (#158)
    n._say = Mock()
    n._contact = Mock()  # (its restore() asks the driver only where a raise is outstanding: test_contact.py)
    n.get_logger = Mock(return_value=Mock())
    n.arm = Mock()
    n.world_state_snapshot = {}  # the orchestrator's world state at the last activate (CapabilityEngine's)
    return n, open_door, close_door


def test_open_raises_before_the_grasp_and_restores_at_the_release(real):
    n, open_door, _ = real

    def run(*args, before_grasp, on_hold, **kwargs):
        # the action's start asks for the default in case the last action's did not come back; then nothing is
        # raised for the view pose, the detection and the way in
        assert n._contact.mock_calls == [call.restore()]
        before_grasp()
        on_hold(True)
        assert n._contact.mock_calls[1:] == [call.raise_to(OPEN)]  # the grasp and the swing
        on_hold(False)
        assert n._contact.mock_calls[1:] == [call.raise_to(OPEN), call.restore()]  # the push-open: the default again
        return True

    open_door.run.side_effect = run
    n.execute("open", {"execute": True, "push_open": True}, FakeCtx())
    assert n._contact.mock_calls == [call.restore(), call.raise_to(OPEN), call.restore(), call.restore()]


def test_open_that_stops_holding_the_handle_restores_the_default(real):
    n, open_door, _ = real

    def run(*args, before_grasp, on_hold, **kwargs):
        before_grasp()
        on_hold(True)
        raise FakeRefused("swing re-check from the real grasp failed -- stopping, still holding the handle.")

    open_door.run.side_effect = run
    with pytest.raises(EngineError):
        n.execute("open", {"execute": True}, FakeCtx())
    assert n._contact.mock_calls == [call.restore(), call.raise_to(OPEN), call.restore()]


def test_close_raises_for_its_push_only(real):
    n, _, close_door = real
    n.execute("close", {"execute": True}, FakeCtx())
    assert n._contact.during.call_count == 0  # close_door.run enters it around the streamed lines
    close_door.run.call_args.kwargs["pushing"]()
    assert n._contact.during.mock_calls == [call(CLOSE)]
    assert n._contact.mock_calls == [call.restore(), call.restore(), call.during(CLOSE)]  # the start, the end


def test_the_mock_asks_the_driver_nothing(real):
    n, open_door, _ = real
    n.mock = True
    n.cfg["mock_fail_repeat"] = 0
    n.execute("open", {"execute": True}, FakeCtx())
    assert open_door.run.call_args.kwargs["before_grasp"] is None
