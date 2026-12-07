"""Offline tests of which executed actions raise the arm driver's contact thresholds (door_common.contact): the open
and close_base, each to its own parameter; the close, a dry run and the mock ask the driver nothing. No ROS or
hardware: node._contact_expected is loaded through `ast`, as test_fridge_hook_ui_flow.py does for the UI's methods.

    python3 -m pytest -q capabilities/fridge_hook/test/test_fridge_hook_contact_thresholds.py
"""

import contextlib
from unittest.mock import Mock, call

import pytest
from test_fridge_hook_ui_flow import NODE, load

OPEN = [16.0, 16.0, 12.0, 12.0, 7.0, 7.0, 4.0]
CLOSE_BASE = [16.0, 16.0, 12.0, 12.0, 6.0, 6.0, 4.0]


@pytest.fixture
def node():
    scope = load(NODE, {"CONTACT_THRESHOLDS"}, {"_contact_expected"}, contextlib=contextlib)
    n = scope["Capability"]()
    n.mock = False
    n.cfg = {"open_contact_thresholds": OPEN, "close_base_contact_thresholds": CLOSE_BASE}
    n._contact = Mock()
    return n


@pytest.mark.parametrize(("action_id", "thresholds"), [("open", OPEN), ("close_base", CLOSE_BASE)])
def test_an_executed_open_or_close_base_runs_on_its_thresholds(node, action_id, thresholds):
    assert node._contact_expected(True, action_id) is node._contact.during.return_value
    assert node._contact.during.mock_calls == [call(thresholds)]


def test_the_close_runs_on_the_default(node):
    with node._contact_expected(True, "close"):
        pass
    assert node._contact.mock_calls == []


@pytest.mark.parametrize(("execute", "mock"), [(False, False), (True, True)])
def test_a_dry_run_and_the_mock_ask_nothing(node, execute, mock):
    node.mock = mock
    with node._contact_expected(execute, "open"):
        pass
    assert node._contact.mock_calls == []
