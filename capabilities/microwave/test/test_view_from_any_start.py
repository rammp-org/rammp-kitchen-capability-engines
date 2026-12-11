"""CPU tests for the open's way to the view pose from wherever the arm starts, and its return home, on the gen_1_5
arm.

make test-arm ARGS=capabilities/microwave/test/test_view_from_any_start.py
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from capability_engine import sim
from door_common import common as dc
from door_common.common import Refused, short_delta

from microwave import open_door as od

URDF = "/fixtures/urdf/gen_1_5.urdf"  # rammp-arm-test's fixture
VIEW = np.radians(od.VIEW_JOINTS_DEG)
# where grab_container's level return home left the chair's arm on 2026-12-08: the forearm 1 mm under the floor, and
# the open refused to leave it
HOME_LEVEL = np.radians((29.9, -117.9, -178.6, -127.3, 2.1, -64.7, -14.5))
LOW = np.radians((0.0, 75.0, 180.0, -60.0, 0.0, 45.0, 90.0))  # the hand reaching forward and down, under the floor


def line(a, b, n=40):
    d = short_delta(a, b)
    return [a + d * k / n for k in range(n + 1)]


@pytest.fixture(autouse=True)
def gen_1_5(monkeypatch, tmp_path):
    """The chair's arm with the microwave's door_common values, each put back afterwards: other tests share them."""
    for name, value in list(vars(dc).items()):
        if name.isupper():
            monkeypatch.setattr(dc, name, value)
    monkeypatch.setattr(sim, "_KEEP_OUT", sim._KEEP_OUT)
    sim.make_sim(URDF)
    dc.enable_chair_collision()
    od.constants.configure(tmp_path)
    monkeypatch.setattr(dc, "FREE_MOVE_MIN_Z", od.FREE_MOVE_MIN_Z)
    monkeypatch.setattr(dc, "say", lambda *a, **k: None)


def lowest(q):
    return dc._lowest(sim.make_sim()[1], q)[0]


def test_a_path_asked_to_may_leave_a_start_under_the_floor():
    assert lowest(HOME_LEVEL) < od.FREE_MOVE_MIN_Z < lowest(VIEW)
    assert "under the floor" in dc.path_below_floor(line(HOME_LEVEL, VIEW))  # as every other move is still checked
    assert dc.path_below_floor(line(HOME_LEVEL, VIEW), from_under_floor=True) == ""


def test_a_path_from_over_the_floor_may_not_go_under_it():
    assert lowest(LOW) < od.FREE_MOVE_MIN_Z
    assert "under the floor" in dc.path_below_floor(line(VIEW, LOW), from_under_floor=True)


def test_a_path_from_under_the_floor_may_not_go_lower_stay_or_come_back():
    lower = LOW + np.radians((0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert lowest(lower) < lowest(LOW) - dc.FREE_MOVE_START_DIP_M
    assert "under where it started" in dc.path_below_floor(line(LOW, lower), from_under_floor=True)
    assert "still at z" in dc.path_below_floor([LOW, LOW], from_under_floor=True)
    assert "under the floor" in dc.path_below_floor(line(LOW, VIEW) + line(VIEW, LOW), from_under_floor=True)


class Arm:
    """An arm whose planner answers plan_to_joints with `plan(goal, start)`; records the moves it is sent."""

    def __init__(self, q, plan):
        self.q, self.plan, self.sent, self.last_error = np.asarray(q, dtype=float), plan, [], ""

    def raw_joints(self):
        return self.q.copy()

    def plan_to_joints(self, goal, start):
        return self.plan(np.asarray(goal, dtype=float), np.asarray(start, dtype=float))

    def execute_joint_trajectory(self, names, points, speed_scale=None):
        self.sent.append("trajectory")
        self.q = np.asarray(points[-1][1], dtype=float)
        return SimpleNamespace(error_code=0, error_string="")

    def move_joints(self, qs):
        self.sent.append("direct")
        self.q = np.asarray(qs[-1], dtype=float)
        return True


def straight(goal, start):
    qs = np.array(line(start, goal))
    return SimpleNamespace(success=True, message="", q=qs, qd=np.zeros_like(qs), t=np.linspace(0.0, 4.0, len(qs)))


def test_to_the_view_pose_from_the_level_home():
    arm = Arm(HOME_LEVEL, straight)
    with pytest.raises(Refused, match="under the floor"):  # as it was refused on the chair
        dc.checked_curobo_move(arm, VIEW, "to view pose", keep_shape=False)
    assert arm.sent == []
    assert dc.checked_curobo_move(arm, VIEW, "to view pose", keep_shape=False, from_under_floor=True)
    assert arm.sent == ["trajectory"]
    np.testing.assert_allclose(arm.q, VIEW)


@pytest.mark.parametrize("step", [od._view_step, od.close_view_step])
def test_both_view_steps_may_start_under_the_floor(monkeypatch, step):
    """The open's and the close's: the close follows a grab that ends at the level home."""
    asked = {}
    monkeypatch.setattr(od, "plan_view", lambda *a, **k: (VIEW, sim.tool_pose(*sim.make_sim(), VIEW)[0]))
    monkeypatch.setattr(dc, "checked_curobo_move", lambda ai, q, label, **kw: asked.update(kw) or True)
    monkeypatch.setattr(od.time, "sleep", lambda s: None)
    monkeypatch.setattr(od, "say", lambda *a, **k: None)
    arm = Arm(HOME_LEVEL, straight)
    arm.get_state = lambda: {
        "position": HOME_LEVEL,
        "ee_pos": [*sim.tool_pose(*sim.make_sim(), HOME_LEVEL)[0], 0, 0, 0, 1],
    }
    if step is od._view_step:
        assert step(False, False, arm, *sim.make_sim(), True) is False
        # the open's, a little faster than the other free moves (12-09)
        assert asked.pop("speed_scale") == pytest.approx(od.rammp_arm.GO_TO_SPEED_SCALE * od.VIEW_MOVE_FASTER)
    else:
        assert step(arm, True) == ""
    assert asked == {"keep_shape": False, "from_under_floor": True}


@pytest.mark.parametrize(
    ("view_only", "gripper_pos", "opens"), [(False, 0.9, True), (False, 0.0, False), (True, 0.9, False)]
)
def test_a_closed_gripper_opens_on_the_way_to_the_view_pose(monkeypatch, view_only, gripper_pos, opens):
    """Not after it, the arm still; a view_only goal only moves the arm."""
    ran = []
    monkeypatch.setattr(od, "plan_view", lambda *a, **k: (VIEW, sim.tool_pose(*sim.make_sim(), VIEW)[0]))
    monkeypatch.setattr(od.time, "sleep", lambda s: None)
    monkeypatch.setattr(od, "VIEW_STOP", None)  # _view_step sets it: put back afterwards
    monkeypatch.setattr(od, "say", lambda *a, **k: None)
    arm = Arm(HOME_LEVEL, straight)
    arm.get_state = lambda: {
        "position": HOME_LEVEL,
        "ee_pos": [*sim.tool_pose(*sim.make_sim(), HOME_LEVEL)[0], 0, 0, 0, 1],
        "gripper_pos": gripper_pos,
    }
    arm.gripper = lambda position, **kw: ran.append(("gripper", position)) or True

    def move(ai, q, label, **kw):
        ran.append("move")
        return True

    monkeypatch.setattr(dc, "checked_curobo_move", move)
    od._view_step(view_only, False, arm, *sim.make_sim(), True)
    assert sorted(ran, key=str) == ([("gripper", 0.0)] if opens else []) + ["move"]


# the door file the chair's open saved on 2026-12-08 (arm_mount)
DOOR = {
    "closed_normal": [-0.99992, -0.01256, 0.0],
    "closed_grasp_pos": [0.81305, -0.08516, 0.34892],
    "closed_handle": [0.83180, -0.08493, 0.33876],
    "door_z": [0.27029, 0.46188],
    "hinge": [0.85061, 0.24432, 0.34921],
    "door_open_deg": 90.0,
    "open_sign": -1.0,
}


class HomeArm:
    """Records what it is sent, in order; `reached`: go_to_preset's answer; `world`: set_obstacles' answer."""

    def __init__(self, reached=True, world=True):
        self.reached, self.world, self.sent, self.last_error = reached, world, [], "" if reached else "PLANNING_FAILED"

    def set_obstacles(self, boxes, **kw):
        self.sent.append(sorted(b["name"] for b in boxes))
        return self.world, "" if self.world else "refused"

    def go_to_preset(self, name):
        self.sent.append(name)
        return self.reached


@pytest.fixture
def door_file(monkeypatch):
    monkeypatch.setattr(od, "say", lambda *a, **k: None)
    dc.DOOR_FILE.write_text(json.dumps(DOOR))


DOOR_IN_WORLD = ["door_model_door", "door_model_microwave_body", "door_model_wall"]


@pytest.mark.parametrize("reached", [True, False])
def test_the_open_ends_at_the_home_preset_with_the_open_door_in_curobos_world(door_file, reached):
    arm = HomeArm(reached)
    assert od.return_home(arm) is reached
    assert arm.sent == [DOOR_IN_WORLD, od.HOME_PRESET, []]  # the door's boxes are cleared afterwards
    assert od.RETURNED_HOME is reached


def test_no_return_home_without_the_door_in_curobos_world(door_file):
    arm = HomeArm(world=False)
    assert od.return_home(arm) is False
    assert od.HOME_PRESET not in arm.sent
    assert od.RETURNED_HOME is False


def test_the_view_pose_is_clear_of_the_open_door_the_return_starts_from():
    """Well outside the planner's padding of the door's boxes: the plan home can start."""
    scene, rb = sim.make_sim()
    bodies = dc.DoorFrame(DOOR, DOOR["open_sign"]).bodies(scene, rb, DOOR["door_open_deg"])
    try:
        assert dc.clearance(rb, VIEW, bodies, True)[0] > 0.20
    finally:
        dc.drop(rb, bodies)


class Log:
    def __init__(self, *args):
        self.dir, self.events = Log.tmp, {}
        Log.last = self

    def frame(self, tag):
        pass

    def event(self, name, **kw):
        self.events[name] = kw

    def close(self, ok):
        pass


@pytest.mark.parametrize(
    "execute, opened, push, view_only, goes_home",
    [
        (True, True, True, False, True),
        (False, True, True, False, False),  # a dry run moves nothing
        (True, False, True, False, False),  # the push-open stopped short: the arm holds where it is
        (True, True, False, False, False),  # no push-open: the hand is still on the handle
        (True, True, True, True, False),  # view_only stops at the view pose
    ],
)
def test_run_goes_home_only_after_a_finished_push_open(
    monkeypatch, tmp_path, execute, opened, push, view_only, goes_home
):
    Log.tmp = tmp_path
    monkeypatch.setattr(od, "RunLog", Log)
    monkeypatch.setattr(od, "open_task", lambda *a, **k: True)

    def push_open(ai, execute, on_release=None, on_pushed=None):
        if opened and execute:
            on_pushed()  # the door is pushed open: said before the way back
        return opened

    monkeypatch.setattr(od, "push_open", push_open)
    monkeypatch.setattr(od, "_save_plan", lambda *a, **k: None)
    monkeypatch.setattr(od, "say", lambda *a, **k: None)
    monkeypatch.setattr(od, "RETURNED_HOME", True)  # a run before this one got home
    arm = HomeArm()
    dc.DOOR_FILE.write_text(json.dumps(DOOR))
    opened_then = lambda: arm.sent.append("opened")  # noqa: E731 -- reported open before the arm starts for home
    assert od.run(arm, execute, push=push, view_only=view_only, on_opened=opened_then) is opened
    assert arm.sent == (["opened", DOOR_IN_WORLD, od.HOME_PRESET, []] if goes_home else [])
    assert od.RETURNED_HOME is (True if goes_home else None)
    assert Log.last.events["open"]["returned_home"] is od.RETURNED_HOME


class RefusingArm(HomeArm):
    """go_to_preset's goal refused outright (the driver's "no joint state measured yet", 12-10 22:53) `refusals`
    times, then reached."""

    def __init__(self, refusals):
        super().__init__()
        self.refusals = refusals

    def go_to_preset(self, name):
        self.sent.append(name)
        if self.refusals:
            self.refusals -= 1
            self.last_error = f"RammpArm: go_to_preset {name}: goal REJECTED -- nothing moved"
            return False
        self.last_error = ""
        return True


@pytest.mark.parametrize("refusals", [1, 2, 3])
def test_a_home_goal_the_driver_refused_is_asked_again(door_file, monkeypatch, refusals):
    monkeypatch.setattr(od.time, "sleep", lambda s: None)
    arm = RefusingArm(refusals)
    reached = refusals <= od.HOME_RETRIES
    assert od.return_home(arm) is reached
    assert arm.sent.count(od.HOME_PRESET) == min(refusals, od.HOME_RETRIES) + 1
    assert arm.sent[-1] == []  # the door's boxes cleared after the last try


def test_a_home_plan_that_failed_is_not_asked_again(door_file, monkeypatch):
    monkeypatch.setattr(od.time, "sleep", lambda s: None)
    arm = HomeArm(reached=False)  # PLANNING_FAILED: cuRobo found no way, asking again would find none either
    assert od.return_home(arm) is False
    assert arm.sent.count(od.HOME_PRESET) == 1
