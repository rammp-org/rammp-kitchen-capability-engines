"""The engine's direct UI-bridge panel (ctx.update_user_panel): the goal it opens, coalesces and
closes, on an engine with stubbed ROS clients. No ROS graph: the clients are mocks."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from capability_engine.engine import CapabilityEngine, _Run

TOKEN = bytes([1] * 16)


@pytest.fixture
def engine():
    """A CapabilityEngine without __init__: just the attributes the UI methods read."""
    node = CapabilityEngine.__new__(CapabilityEngine)
    node._assigned_token = TOKEN
    node.get_logger = Mock(return_value=Mock())
    node.get_name = Mock(return_value="test_engine")
    node._ui_request_client = Mock()
    node._ui_update_client = Mock()
    return node


def _update(node, run, message):
    ctx = SimpleNamespace(_run=run)
    return node._ui_update_panel(
        ctx, panel_json={"message": message}, objects=None, selected_instance_id=None
    )


def _accept(node, run):
    """The bridge accepts the goal the last send_goal_async sent: runs _ui_on_goal_response."""
    goal_handle = Mock(accepted=True)
    send_future = Mock()
    send_future.result.return_value = goal_handle
    node._ui_request_client.send_goal_async.return_value.add_done_callback.call_args[0][0](
        send_future
    )
    return goal_handle


def test_the_panel_opens_once_the_bridge_is_back(engine):
    run = _Run("act", None)
    engine._ui_request_client.server_is_ready.return_value = False
    assert not _update(engine, run, "first")
    engine._ui_request_client.server_is_ready.return_value = True
    assert _update(engine, run, "retry")
    engine._ui_request_client.send_goal_async.assert_called_once()


def test_a_closed_run_opens_no_panel(engine):
    run = _Run("act", None)
    engine._ui_request_client.server_is_ready.return_value = True
    engine._ui_close(run)
    assert not _update(engine, run, "too late")
    assert not engine._ui_open_goal(run, TOKEN)
    engine._ui_request_client.send_goal_async.assert_not_called()


def test_an_update_made_while_the_goal_is_accepted_reaches_the_bridge(engine):
    run = _Run("act", None)
    engine._ui_request_client.server_is_ready.return_value = True
    engine._ui_update_client.service_is_ready.return_value = True
    assert _update(engine, run, "first")
    assert _update(engine, run, "second")  # the open is in flight: merged, not sent
    engine._ui_update_client.call_async.assert_not_called()
    _accept(engine, run)
    engine._ui_update_client.call_async.assert_called_once()
    sent = engine._ui_update_client.call_async.call_args[0][0]
    assert json.loads(json.loads(sent.request_json)["panel_json"]) == {"message": "second"}


def _feedback(payload):
    return SimpleNamespace(feedback=SimpleNamespace(feedback_json=json.dumps(payload)))


def test_a_tap_on_the_image_away_from_every_object_reaches_poll_ui_event(engine):
    run = _Run("act", None)
    engine._ui_on_feedback(
        run,
        _feedback(
            {
                "event_type": "image_tapped",
                "stream_id": "engine/overlay",
                "tap_point": [232.6, 300.1],
                "image_size": [640, 360],
            }
        ),
    )
    assert engine._ui_poll_event(SimpleNamespace(_run=run)) == {
        "type": "image_tapped",
        "stream_id": "engine/overlay",
        "tap_point": [232.6, 300.1],
        "image_size": [640, 360],
    }
    assert engine._ui_poll_event(SimpleNamespace(_run=run)) is None


def _refuse_last_update(node):
    """The bridge refuses the last update: the gap between its goal accept and its execute callback,
    or a goal that has ended."""
    future = Mock()
    future.result.return_value = Mock(accepted=False, message="no active RequestUserInput goal")
    node._ui_update_client.call_async.return_value.add_done_callback.call_args[0][0](future)


@pytest.fixture
def later(monkeypatch):
    """The engine's delayed retries, run by hand."""
    pending = []
    monkeypatch.setattr("capability_engine.engine._later", lambda delay_s, fn: pending.append(fn))
    return pending


def _open(engine, run):
    engine._ui_request_client.server_is_ready.return_value = True
    engine._ui_update_client.service_is_ready.return_value = True
    _update(engine, run, "first")
    return _accept(engine, run)  # flushes the merged state as an update


def test_a_refused_update_on_a_live_goal_keeps_the_goal_and_resends(engine, later):
    run = _Run("act", None)
    goal_handle = _open(engine, run)
    _refuse_last_update(engine)  # the bridge hadn't registered the goal yet
    assert run.ui_goal_handle is goal_handle
    engine._ui_request_client.send_goal_async.assert_called_once()  # no second goal
    _update(engine, run, "with buttons")
    later.pop(0)()
    sent = engine._ui_update_client.call_async.call_args[0][0]
    assert json.loads(json.loads(sent.request_json)["panel_json"]) == {"message": "with buttons"}


def test_a_refused_update_after_the_goal_ended_opens_a_new_goal(engine, later):
    run = _Run("act", None)
    _open(engine, run)
    _refuse_last_update(engine)
    run.ui_goal_handle = None  # its result arrived: the goal ended (a button press)
    later.pop(0)()
    assert engine._ui_request_client.send_goal_async.call_count == 2


def test_a_goal_the_bridge_never_takes_updates_for_is_reopened(engine, later):
    run = _Run("act", None)
    _open(engine, run)
    _refuse_last_update(engine)
    while later:
        later.pop(0)()
        _refuse_last_update(engine)
    assert run.ui_goal_handle is None
    assert engine._ui_request_client.send_goal_async.call_count == 2
