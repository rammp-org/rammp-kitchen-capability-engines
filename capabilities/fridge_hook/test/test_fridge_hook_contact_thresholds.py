"""Offline tests of which executed actions raise the arm driver's contact thresholds (door_common.contact): the open,
the close and close_base, each to its own parameter; a dry run and the mock ask the driver nothing. No ROS or
hardware: the node's methods are loaded through `ast`, as test_fridge_hook_ui_flow.py does for the UI's.

    python3 -m pytest -q capabilities/fridge_hook/test/test_fridge_hook_contact_thresholds.py
"""

import contextlib
from unittest.mock import Mock, call

import pytest
from test_fridge_hook_ui_flow import NODE, load

OPEN = [16.0, 16.0, 12.0, 12.0, 7.0, 7.0, 4.0]
CLOSE = [16.0, 16.0, 12.0, 12.0, 6.0, 6.0, 4.0]
CLOSE_BASE = [16.0, 16.0, 12.0, 12.0, 6.5, 6.5, 4.0]


@pytest.fixture
def node():
    scope = load(NODE, set(), {"_contact_expected", "_open_contact"}, contextlib=contextlib)
    n = scope["Capability"]()
    n.mock = False
    n.cfg = {
        "open_contact_thresholds": OPEN,
        "close_contact_thresholds": CLOSE,
        "close_base_contact_thresholds": CLOSE_BASE,
    }
    n._contact = Mock()
    return n


@pytest.mark.parametrize(("action_id", "thresholds"), [("close", CLOSE), ("close_base", CLOSE_BASE)])
def test_an_executed_close_runs_its_contact_on_its_thresholds(node, action_id, thresholds):
    assert node._contact_expected(True, action_id) is node._contact.during.return_value
    assert node._contact.during.mock_calls == [call(thresholds)]


@pytest.mark.parametrize(("execute", "mock"), [(False, False), (True, True)])
def test_a_dry_run_and_the_mock_ask_nothing(node, execute, mock):
    node.mock = mock
    with node._contact_expected(execute, "close"):
        pass
    assert node._contact.mock_calls == []


def test_the_open_raises_when_its_contact_starts_and_restores_when_it_is_over(node):
    node._open_contact(True)
    assert node._contact.mock_calls == [call.raise_to(OPEN)]
    node._open_contact(False)
    assert node._contact.mock_calls == [call.raise_to(OPEN), call.restore()]
