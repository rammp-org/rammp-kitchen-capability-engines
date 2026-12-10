"""door_common.contact: a task's contact phase raises the arm driver's contact thresholds and puts the default back.

make test-arm ARGS=shared/door_common/test/test_contact.py
"""

import pytest
from rammp_arm_interfaces.srv import SetContactThresholds

from door_common import contact

DOOR = [16.0, 16.0, 12.0, 12.0, 7.0, 7.0, 4.0]
CUSTOM, DEFAULT = SetContactThresholds.Request.PROFILE_CUSTOM, SetContactThresholds.Request.PROFILE_DEFAULT


class _Future:
    def __init__(self, result):
        self._result = result

    def done(self):
        return self._result is not None

    def result(self):
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class _Client:
    """The driver's service: answers each request with `answer(request)` (None: no answer in time)."""

    def __init__(self, answer, up=True):
        self.answer, self.up, self.requests = answer, up, []

    def wait_for_service(self, timeout_sec=None):
        return self.up

    def call_async(self, request):
        self.requests.append(request)
        self.pending = _Future(self.answer(request))
        return self.pending

    def remove_pending_request(self, future):
        assert future is self.pending
        self.removed = True


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(("info", text))

    def error(self, text):
        self.lines.append(("error", text))


class _Node:
    def __init__(self, client):
        self.client, self.log = client, _Log()

    def create_client(self, srv_type, name):
        assert (srv_type, name) == (SetContactThresholds, "/set_contact_thresholds")
        return self.client

    def get_logger(self):
        return self.log


class _Arm:
    class _driver:
        token = bytes(range(16))


def _accept(request):
    values = list(request.custom) or [16.0, 16.0, 12.0, 12.0, 4.0, 4.0, 4.0]
    return SetContactThresholds.Response(accepted=True, profile=request.profile, thresholds=values)


def _refuse(request):
    return SetContactThresholds.Response(accepted=False, message="contact detection not available")


def _thresholds(client, monkeypatch):
    monkeypatch.setattr(contact, "WAIT_S", 0.05)
    node = _Node(client)
    return contact.ContactThresholds(node, _Arm()), node


def test_the_phase_runs_on_the_custom_thresholds_and_the_default_comes_back(monkeypatch):
    client = _Client(_accept)
    thresholds, node = _thresholds(client, monkeypatch)
    with thresholds.during(DOOR):
        assert [(r.profile, list(r.custom)) for r in client.requests] == [(CUSTOM, DOOR)]
    assert [(r.profile, list(r.custom)) for r in client.requests] == [(CUSTOM, DOOR), (DEFAULT, [])]
    assert all(bytes(r.token) == _Arm._driver.token for r in client.requests)
    assert [level for level, _ in node.log.lines] == ["info", "info"]


def test_the_default_comes_back_when_the_phase_fails(monkeypatch):
    client = _Client(_accept)
    thresholds, _ = _thresholds(client, monkeypatch)
    with pytest.raises(RuntimeError), thresholds.during(DOOR):
        raise RuntimeError("the swing stopped")
    assert [r.profile for r in client.requests] == [CUSTOM, DEFAULT]


def test_restore_asks_once(monkeypatch):
    client = _Client(_accept)
    thresholds, _ = _thresholds(client, monkeypatch)
    thresholds.restore()  # nothing raised: nothing asked
    assert client.requests == []
    thresholds.raise_to(DOOR)
    thresholds.restore()
    thresholds.restore()
    assert [r.profile for r in client.requests] == [CUSTOM, DEFAULT]


def test_a_refusal_does_not_stop_the_task(monkeypatch):
    client = _Client(_refuse)
    thresholds, node = _thresholds(client, monkeypatch)
    ran = []
    with thresholds.during(DOOR):
        ran.append(True)
    assert ran == [True]
    assert [r.profile for r in client.requests] == [CUSTOM]  # refused: nothing changed, nothing to put back
    assert "contact detection not available" in node.log.lines[0][1]


def test_no_service_does_not_stop_the_task(monkeypatch):
    client = _Client(_accept, up=False)
    thresholds, _ = _thresholds(client, monkeypatch)
    with thresholds.during(DOOR):
        pass
    assert client.requests == []


def test_an_unanswered_raise_is_still_put_back(monkeypatch):
    client = _Client(lambda request: None if request.profile == CUSTOM else _accept(request))
    thresholds, node = _thresholds(client, monkeypatch)
    with thresholds.during(DOOR):
        pass
    assert [r.profile for r in client.requests] == [CUSTOM, DEFAULT]  # the driver may have applied it
    assert client.removed  # the request that timed out is not left pending on the client


def test_a_call_that_fails_does_not_stop_the_task_and_is_still_put_back(monkeypatch):
    client = _Client(lambda request: RuntimeError("the call failed") if request.profile == CUSTOM else _accept(request))
    thresholds, node = _thresholds(client, monkeypatch)
    with thresholds.during(DOOR):
        pass
    assert "the call failed" in node.log.lines[0][1]
    assert [r.profile for r in client.requests] == [CUSTOM, DEFAULT]  # it was sent: the driver may have applied it


def test_a_restore_that_fails_does_not_hide_how_the_task_ended(monkeypatch):
    client = _Client(lambda request: _accept(request) if request.profile == CUSTOM else RuntimeError("shut down"))
    thresholds, node = _thresholds(client, monkeypatch)
    with pytest.raises(KeyError), thresholds.during(DOOR):
        raise KeyError("the task's own error")
    assert node.log.lines[-1][0] == "error"


def test_a_client_that_cannot_be_made_does_not_stop_the_task(monkeypatch):
    thresholds, node = _thresholds(_Client(_accept), monkeypatch)
    node.create_client = lambda *a: (_ for _ in ()).throw(RuntimeError("context is shut down"))
    with thresholds.during(DOOR):
        pass
    assert "context is shut down" in node.log.lines[0][1]
    assert len(node.log.lines) == 1  # nothing was sent, so there is nothing to put back


def test_a_default_that_does_not_come_back_is_an_error(monkeypatch):
    client = _Client(lambda request: _accept(request) if request.profile == CUSTOM else None)
    thresholds, node = _thresholds(client, monkeypatch)
    with thresholds.during(DOOR):
        pass
    assert node.log.lines[-1][0] == "error"
    thresholds.restore()  # ... and the next restore asks again
    assert [r.profile for r in client.requests] == [CUSTOM, DEFAULT, DEFAULT]


def test_parameter_must_be_seven_positive_numbers():
    assert contact.parameter("open_contact_thresholds", [16, 16, 12, 12, 7, 7, 4]) == DOOR
    for bad in ([16.0] * 6, [16.0] * 6 + [0.0], [16.0] * 6 + [float("nan")], "loose"):
        with pytest.raises(ValueError, match="open_contact_thresholds"):
            contact.parameter("open_contact_thresholds", bad)


def test_a_restore_that_fails_after_one_that_came_back_does_not_hide_how_the_task_ended(monkeypatch):
    """rclpy refuses a second severity from one log line (ValueError "Logger severity cannot be changed between calls"):
    12-08 close_base, a restore refused under the e-stop after one that came back replaced the push's own error."""
    from rclpy.logging import get_logger

    client = _Client(_accept)
    thresholds, node = _thresholds(client, monkeypatch)
    logger = get_logger("test_contact_restore")  # one instance, as a node's get_logger(): rclpy keys its lines on it
    node.get_logger = lambda: logger
    with thresholds.during(DOOR):
        pass
    client.answer = lambda request: _accept(request) if request.profile == CUSTOM else _refuse(request)
    with pytest.raises(KeyError), thresholds.during(DOOR):
        raise KeyError("the task's own error")
