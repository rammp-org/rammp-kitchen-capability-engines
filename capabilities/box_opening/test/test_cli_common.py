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

    def planner_own_world(self, timeout_s=10.0):
        pass


@pytest.fixture
def ros(monkeypatch):
    fake = _Rclpy()
    monkeypatch.setattr(cli_common, "rclpy", fake)
    monkeypatch.setattr(cli_common, "install_sigint", lambda flag: None)
    monkeypatch.setattr(cli_common, "PlannerClient", _Client)
    fake.at_exit = []
    monkeypatch.setattr(cli_common.atexit, "register", lambda fn, *args: fake.at_exit.append((fn, args)))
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
    assert ros.at_exit == [(client.planner_own_world, (cli_common.EXIT_CLEAR_S,))]


def test_the_exit_clear_ends_well_inside_the_nodes_kill():
    """The node kills a run SHUTDOWN_WAIT_S after its stop (docker stop): the exit clear waits EXIT_CLEAR_S for
    the service and as long again for its answer, and must be over before that."""
    from box_opening import node

    assert 2 * cli_common.EXIT_CLEAR_S <= node.SHUTDOWN_WAIT_S - 1.0


def test_a_shell_not_on_cyclone_never_reaches_ros(ros, monkeypatch):
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")
    with pytest.raises(SystemExit):
        cli_common.init_runtime(execute=True)
    assert not ros.inited
