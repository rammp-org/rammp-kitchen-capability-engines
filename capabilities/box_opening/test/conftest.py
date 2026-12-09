"""Shared test doubles and fixtures.

FakeClient stands in for runtime.client.PlannerClient: plans are
two-point straight lines from the given start, executions teleport the
live joints to the goal unless scripted, worlds are recorded. FakeStore
stands in for worlds.WorldStore: records every push and returns the
world's name as its path. `leg` and `runner` build Runner inputs; the
`ctx` fixture is a mission context around the shipped container config
with a detected pose on the bench.
"""

import os
import sys
from pathlib import Path

import pytest

# box_opening from this checkout, and capability_engine and capability_ui beside it. Run from the repo root (the
# tests' paths are the root's), with ROS 2 Humble, the RAMMP interfaces and a build of this
# package sourced (its config is read from the install's share/):
#   python3 -m pytest -q capabilities/box_opening/test
# test_node.py needs capability_engine's PyBullet too; the capability's image has everything:
#   make build CAP=box_opening
#   docker run --rm --network host -e ROS_DOMAIN_ID=42 -v $PWD:/repo:ro -w /repo \
#     ghcr.io/rammp-org/rammp-kitchen-capability-engines/box_opening:dev \
#     bash -c "pip install -q pytest && python3 -m pytest -q -p no:cacheprovider capabilities/box_opening/test"
HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(HERE),
    str(HERE.parents[1] / "capability_engine"),
    str(HERE.parents[1] / "shared" / "capability_ui"),
    str(HERE.parents[1] / "shared" / "map_picker"),
]
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # noqa: E402

from box_opening.models.container import ContainerModel, ContainerPose  # noqa: E402
from box_opening.primitives.core import Ctx  # noqa: E402
from box_opening.runtime.legs import Kind, Leg  # noqa: E402
from box_opening.runtime.runner import Runner  # noqa: E402

# no test run records the lid-off's video of the cameras (perception/camera_video) unless it asks
os.environ.setdefault("BOX_OPENING_VIDEO", "0")
# nor holds its lines out of a chair (runtime/body) unless it asks: the bench has none
os.environ.setdefault("BOX_OPENING_BODY_LAYERS", "")
# nor takes its rest pose from a robot's config (runtime/rest) unless it asks: constants.HOME as written
os.environ.setdefault("BOX_OPENING_REST_POSE", "")
# nor reads a robot's own camera mounts (perception/d405.robot_mount) unless it asks: a robot config
# mounted where the tests run must not change what they measure
os.environ.setdefault("BOX_OPENING_ROBOT_CAMERAS", "")

# The recorded fixtures (camera frames, flatbot's arm URDF and joint states, grip close-ups) are
# kept out of this repo: no data files in git. Point BOX_OPENING_TEST_DATA at a copy, or put one
# in test/data (git ignores it). A test that reads a fixture that is not there skips.
DATA = Path(os.environ.get("BOX_OPENING_TEST_DATA") or Path(__file__).resolve().parent / "data")


def fixture_path(name):
    """A recorded fixture's path. The calling test skips when the fixture is absent."""
    path = DATA / name
    if not path.is_file():
        pytest.skip("recorded fixture %s is not in %s (set BOX_OPENING_TEST_DATA)" % (name, DATA))
    return path


def flatbot_urdf():
    """flatbot's arm URDF (2026-10-21, with arm_mount), as a str path. Skips the test without it."""
    return str(fixture_path("arm_flatbot_20261021.urdf"))


SENSOR_PUCK_M = 0.014  # Kinova's sensor puck (KR44492) between the flange and the gripper, remeasured 2026-11-12


def puck_urdf(tmp_path, puck_m=SENSOR_PUCK_M):
    """The same arm described WITH the sensor puck, as a str path (written in `tmp_path`): flatbot's
    2026-10-21 URDF with the three joints the puck changes, as kinova-gen3-ros2 renders them for
    mount.yaml's `wrist: sensor_puck` (flatbot and gen_1_5 since rammp-deployments #149). The live
    description saved from gen_1_5 on 2026-11-19 differs from the 10-21 file in exactly these: a
    massless arm_sensor_puck_link on the flange, the gripper's base `puck_m` out on it, and
    arm_tool_frame as much further out (0.134). Skips the test without the 10-21 file."""
    import xml.etree.ElementTree as ET

    tree = ET.parse(flatbot_urdf())
    root = tree.getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    joints["arm_tool_frame_joint"].find("origin").set("xyz", "0 0 %g" % (0.120 + puck_m))
    base = joints["arm_robotiq_85_base_joint"]
    base.find("parent").set("link", "arm_sensor_puck_link")
    base.find("origin").set("xyz", "0 0 %g" % puck_m)
    ET.SubElement(root, "link", name="arm_sensor_puck_link")
    j = ET.SubElement(root, "joint", name="arm_sensor_puck_joint", type="fixed")
    ET.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(j, "parent", link="arm_end_effector_link")
    ET.SubElement(j, "child", link="arm_sensor_puck_link")
    out = Path(tmp_path) / "arm_flatbot_sensor_puck.urdf"
    tree.write(out)
    return str(out)


def both_chains(tmp_path):
    """(the chain a run builds on the description without the puck, on the one with it)."""
    from box_opening.runtime.kinematics import ArmChain

    return ArmChain(root="arm_mount", path=flatbot_urdf()), ArmChain(root="arm_mount", path=puck_urdf(tmp_path))


def flange_pose(chain, q):
    """(R, t) of the flange at joints `q`, by the chain's own FK with its tool frame taken out."""
    import numpy as np

    R, t = chain.fk(q)
    return np.asarray(R, float), np.asarray(t, float) - np.asarray(R, float) @ chain.tool_from_tip


def arm_poses(n=12):
    """`n` joint states scattered a radian round HOME."""
    import numpy as np

    from box_opening.constants import HOME

    rng = np.random.default_rng(3)
    return [list(np.asarray(HOME) + rng.uniform(-1.0, 1.0, 7)) for _ in range(n)]


@pytest.fixture(autouse=True)
def no_lid_net(monkeypatch):
    """No node here serves the look's lid net (perception/lid_net), whatever GPU and model the machine has: a
    node built in a test loads none, and the look finds none, as without a GPU. A test of the net sets its own."""
    from box_opening.perception import lid_net

    monkeypatch.setattr(lid_net, "serve", lambda *a, **kw: None)
    monkeypatch.setattr(lid_net, "ready", lambda *a, **kw: (None, "no lid net in the tests"))


@pytest.fixture(autouse=True)
def descents_at_the_runs_speed(monkeypatch):
    """The runner's descents onto something (runner.CONTACT_LEGS) fly at the run's speed, as before they were held
    at slow mode's: every timing these tests check stays the one they were written for. Its own test sets it."""
    from box_opening.runtime import runner

    monkeypatch.setattr(runner, "CONTACT_TIME_SCALE", 1.0)


@pytest.fixture
def approach_state():
    """runtime/approach's chain, root and body model put back after a test that sets them."""
    from box_opening.runtime import approach

    saved = (approach._ROOT, approach._URDF_PATH, approach._CHAIN, approach._GRAVITY, approach._BODY)
    yield
    approach._ROOT, approach._URDF_PATH, approach._CHAIN, approach._GRAVITY, approach._BODY = saved


# flatbot's HOME from 2026-10-21 until 2026-11-09, when the arm moved 8 in forward on the chair and
# constants.HOME became a temporary one clear of the armrest. Every recorded flatbot run these tests
# replay started here, and the poses many of them are built on were chosen near it: those tests pin it
# (pytestmark = pytest.mark.usefixtures("home_20261021")) rather than follow constants.HOME.
HOME_20261021 = [0.067, -1.897, -3.137, -2.269, -0.211, -0.683, 1.725]


@pytest.fixture
def home_20261021():
    """constants.HOME set to the 2026-10-21 HOME for the test, and put back after. Every module that
    imported HOME holds the same list (nothing copies it at import), so it is changed in place."""
    from box_opening import constants

    saved = list(constants.HOME)
    constants.HOME[:] = HOME_20261021
    yield constants.HOME
    constants.HOME[:] = saved


CFG = "capabilities/box_opening/config/containers/oxo_pop.yaml"

Q0 = [0.0] * 7
Q1 = [0.1] * 7
Q2 = [0.2] * 7


def traj(start, end, dt=1.0):
    t = JointTrajectory()
    t.joint_names = ["joint_%d" % i for i in range(1, 8)]
    for i, row in enumerate([start, end]):
        p = JointTrajectoryPoint()
        p.positions = [float(v) for v in row]
        p.velocities = [0.0] * 7
        p.accelerations = [0.0] * 7
        p.time_from_start.sec = int(i * dt)
        t.points.append(p)
    return t


class FakeClient:
    def __init__(self):
        self.live = list(Q0)
        self.efforts = True
        self.armed = True  # the client's motion latch (only --execute sets it)
        self.joint_names = ["joint_%d" % i for i in range(1, 8)]
        self.gripper_sent = []  # every gripper command that went out
        self.executed = []  # (n_points, speed)
        self.exec_starts = []  # first waypoint of each executed trajectory
        self.guards = []  # the guard object each execution carried (or None)
        self.worlds_pushed = []
        self.plans = []  # scripted plan_to_* responses (FIFO), else auto
        self.exec_script = []  # scripted execute outcomes (FIFO)
        self.approach_offsets = []  # per plan_to_pose call
        self.joint_starts = []  # per plan_to_joints call
        self.joint_targets = []  # the q7 each plan_to_joints was asked for
        self.contact_at = [0.45, 0.0, 0.085]  # fingertip TF at a guard trip
        self.primes = []  # the joints each prime_compliant was handed (None: the live ones)
        self.stills = []  # each wait_still: how many executions had gone out by then
        self.reads = []  # each knuckle_after: how many executions had gone out by then
        self.read_at = 0.0  # the stamp of the last /joint_states message knuckle_after heard

    def joints(self):
        return list(self.live)

    def prime_compliant(self, q=None):
        self.primes.append(None if q is None else [float(v) for v in q])
        return True

    def wait_still(self):
        self.stills.append(len(self.executed))
        return 0.0, False  # standing still at once: nothing settles here

    def knuckle_after(self, after, timeout_s):
        """The next /joint_states message's knuckle, gripper_cmd(None)'s, a 49 Hz stream's period after
        `after` (None: after the last heard); one gripper_cmd cannot read: no message came, None."""
        self.reads.append(len(self.executed))
        ok, pos, _stalled = self.gripper_cmd(None)
        if not ok:
            return None
        self.read_at = (self.read_at if after is None else float(after)) + 1.0 / 49.0
        return float(pos), self.read_at

    def wrist_efforts(self):
        return [0.0] * 4 if self.efforts else None

    def efforts_present(self):
        return self.efforts

    def settled_efforts(self, duration_s=0.15, settle_s=0.15, timeout_s=2.0):
        return ([0.0] * 4, list(self.live)) if self.efforts else None

    def contact_xyz(self, timeout_s=0.25):
        return list(self.contact_at) if self.contact_at is not None else None

    def _plan(self, end, start):
        class R:
            success = True
            message = "ok"

        R.trajectory = traj(start if start else self.live, end)
        return R

    def plan_to_pose(self, xyz, quat_xyzw, start_joints, approach_offset_m=0.0):
        self.approach_offsets.append(float(approach_offset_m))
        if self.plans:
            return self.plans.pop(0)
        return self._plan(Q1, start_joints)

    def plan_to_joints(self, q7, start_joints):
        self.joint_starts.append(list(start_joints))
        self.joint_targets.append([float(v) for v in q7])
        if self.plans:
            return self.plans.pop(0)
        return self._plan(list(q7), start_joints)

    def execute(self, traj_, speed, guard=None, while_running=None, stop_when=None, gains=None):
        self.executed.append((len(traj_.points), speed))
        self.gains_sent = getattr(self, "gains_sent", []) + [gains]
        self.exec_starts.append(list(traj_.points[0].positions))
        self.guards.append(guard)
        info_extra = {}
        if stop_when is not None:
            stop_when(0.5)  # the real client polls it while the motion flies
        if while_running is not None and guard is None:
            try:
                info_extra["while_running"] = while_running()
            except Exception as exc:
                info_extra["while_running_error"] = str(exc)
        if self.exec_script:
            outcome, info = self.exec_script.pop(0)
        else:
            outcome, info = (
                "arrived",
                {
                    "message": "ok",
                    "progress": 1.0,
                    "torque_peak": 0.0,
                },
            )
        if outcome != "failed":
            self.live = list(traj_.points[-1].positions)
        info = dict(info)
        info.update(info_extra)
        return outcome, info

    def set_world(self, world):
        self.worlds_pushed.append(str(world))
        return True, "ok"

    def motion_enabled(self):
        return self.armed

    def gripper_send(self, position):
        self.gripper_sent.append(float(position))
        return ("handle", float(position))

    def gripper_join(self, handle):
        return True, float(handle[1]), False

    def gripper_cmd(self, position):
        return True, float(position if position is not None else 0.0), False


class FakeStore:
    def __init__(self):
        self.pushes = []  # (kind, kwargs) — world-shape assertions
        self.table_extent = None  # the surveyed bench: no measured table
        self.table_top_z = -0.027  # world_bench.yaml's surveyed table top
        self.base_frame = "base_link"  # the bench's planning frame (WorldStore.base_frame)

    def push_name(self, kind, **kw):
        self.pushes.append((kind, kw))
        tag = kw.get("tag", "")
        name = kind + (("_" + tag) if tag else "")
        return name, name + ".yaml"


def leg(
    name,
    start=Q0,
    end=Q1,
    chain=0,
    speed=0.25,
    world="full",
    guard=None,
    kind=Kind.MOTION,
    verify=None,
    cmd=None,
):
    return Leg(
        name=name,
        kind=kind,
        traj=traj(start, end) if kind is Kind.MOTION else None,
        speed=speed,
        guard=guard,
        world=world,
        chain=chain,
        target=("joints", end) if kind is Kind.MOTION else None,
        goal_joints=end if kind is Kind.MOTION else None,
        verify=verify,
        gripper_cmd=cmd,
    )


def runner(client, tmp_path, side_files=True):
    """A Runner logging to `tmp_path`, keeping its flight files (a run does only where it keeps
    its frames: Runner.side_files)."""
    r = Runner(client, log_dir=tmp_path, side_files=side_files)
    return r


# where the lid goes in the `ctx` fixture: a run resolves its own before the
# press (reach_lid_off.resolve_lid_drop); nowhere is configured to fall back to
LID_SPOT = ContainerPose(xyz=(0.45, -0.25, -0.027), yaw=0.0)


@pytest.fixture
def ctx():
    """A mission context: the shipped container, detected on the bench,
    its lid's spot resolved (LID_SPOT)."""
    return Ctx(
        model=ContainerModel.load(CFG),
        cpose=ContainerPose(xyz=(0.45, 0.0, -0.07), yaw=0.0),
        client=FakeClient(),
        worlds=FakeStore(),
        config_path=CFG,
        lid_drop=LID_SPOT,
    )
