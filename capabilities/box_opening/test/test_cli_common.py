"""The CLIs' runtime wiring: nothing reaches ROS off Cyclone, and only
--execute arms the client (the driver has no dry-run gate of its own).

rclpy is replaced because these assertions are about what happens before
and around it — a real init would join a live graph."""

import pytest

from box_opening.tasks import cli_common


class _Rclpy:
    def __init__(self):
        self.inited = False

    def init(self, **_kw):
        self.inited = True

    def create_node(self, name):
        return object()


class _Client:
    def __init__(self, node, abort=None, motion_enabled=False):
        self.armed = motion_enabled

    def planner_own_world(self):
        pass


@pytest.fixture
def ros(monkeypatch):
    fake = _Rclpy()
    monkeypatch.setattr(cli_common, "rclpy", fake)
    monkeypatch.setattr(cli_common, "install_sigint", lambda flag: None)
    monkeypatch.setattr(cli_common, "PlannerClient", _Client)
    fake.at_exit = []
    monkeypatch.setattr(cli_common.atexit, "register", fake.at_exit.append)
    return fake


def test_only_execute_arms_the_client(ros, monkeypatch):
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp")
    _node, dry = cli_common.init_runtime(execute=False)
    _node, live = cli_common.init_runtime(execute=True)
    assert dry.armed is False
    assert live.armed is True


def test_however_a_run_ends_its_table_box_is_cleared_from_the_planner(ros, monkeypatch):
    """Done, refused, failed or cancelled (a Ctrl+C is a KeyboardInterrupt, then sys.exit): every CLI's process
    ends through the interpreter's exit, where the client clears what it may have left in the planner."""
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp")
    _node, client = cli_common.init_runtime(execute=True)
    assert ros.at_exit == [client.planner_own_world]


def test_a_shell_not_on_cyclone_never_reaches_ros(ros, monkeypatch):
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
    with pytest.raises(SystemExit):
        cli_common.init_runtime(execute=True)
    assert not ros.inited
