"""A CPU stand-in for self.arm's cuRobo planner and driver, for the fridge's planning tests (no GPU
in this image).

FakeCurobo answers the calls the fridge's planning makes, on the flatbot model these tests run on:
plan_to_pose solves the goal with the node's own local IK (kinematics.Chain) and goes there in a
straight joint-space line; blend joins the legs end to end; set_obstacles records the boxes it is
given; execute_joint_trajectory jumps to the trajectory's end; gripper records its call. It checks
NO collisions -- that is cuRobo's, checked in data/curobo_sim's GPU harness: these tests cover the
control flow, the worlds pushed, the trajectories sent and the files written. `unreachable(pos,
quat, world)` lets a test say which goals cuRobo finds no arm configuration for. Nothing here can
reach a real arm.
"""

import json
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from fridge_hook import constants, motion, planning, world
from fridge_hook._door import common as dc
from fridge_hook._door import open_door as shared
from fridge_hook.kinematics import Chain
from fridge_hook.planning import Planner
from fridge_hook.world import OBSTACLE_PREFIX, PlannerWorld

URDF = Path("/fixtures/urdf/flatbot.urdf")  # the 30-deg flatbot arm (rammp-arm-test's fixture)
FRIDGE_START = np.radians(
    (98.8, 10.2, 179.5, -94.7, 98.7, 100.2, 16.1)
)  # the web app's Fridge pose
HANDLE = np.array(
    [0.85, -0.20, 0.30]
)  # in the placement that passed (MOUNTS[30]), the 11-01 handle height
NORMAL = np.array([-1.0, 0.0, 0.0])  # the door square to the arm
HANDLE_QUAT = np.array([-0.5, 0.5, 0.5, -0.5])  # shared_perception.HANDLE_QUAT
IK_FAIL = "MotionGenStatus.IK_FAIL: no collision-free joint solution AT the goal"


@dataclass
class Plan:
    success: bool
    message: str
    t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    q: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))
    qd: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))
    planning_time: float = 0.0
    corner_m: np.ndarray = field(default_factory=lambda: np.zeros(0))


def door_is_open(obstacles):
    """True when `obstacles` (a pushed world) holds a door slab turned off the cabinet (open),
    wherever it is: also one shifted by a planned wheelchair move (door_where_it_stands tells them
    apart)."""
    by = {b["name"]: b for b in obstacles}
    if "door" not in by or "body" not in by:
        return False
    return abs(by["door"]["rpy_deg"][2] - by["body"]["rpy_deg"][2]) > 1.0


def unshifted_push_blocked(pos, quat, obstacles):
    """Reject the push entry behind the live door while allowing the pull and release."""
    if not isinstance(obstacles, list) or not door_is_open(obstacles):
        return False
    boxes = {box["name"]: np.asarray(box["position"]) for box in obstacles}
    front = boxes["handle"][:2] - boxes["door"][:2]
    # The bar is offset toward the free edge as well as in front of the slab.
    yaw = next(box for box in obstacles if box["name"] == "door")["rpy_deg"][2]
    radians = np.radians(yaw)
    normal = np.array([np.cos(radians), np.sin(radians)])
    normal *= np.sign(front @ normal)
    return bool((np.asarray(pos)[:2] - boxes["door"][:2]) @ normal < 0)


def door_where_it_stands(obstacles):
    """True when `obstacles` holds the open door where the door file puts it: not shifted by a
    wheelchair move. The close plans against the door shifted by a move under the same box names
    (the after-move check, 11-12), so a fake cuRobo that means "the door where it stands now is in
    the way" must check where the door is, not its name."""
    if not door_is_open(obstacles) or not dc.DOOR_FILE.exists():
        return False
    door = json.loads(dc.DOOR_FILE.read_text())
    want = world.FridgeModel(door).slab(float(door["door_open_deg"]))[0]["position"]
    got = next(b for b in obstacles if b["name"] == "door")["position"]
    return float(np.linalg.norm(np.subtract(got[:2], want[:2]))) < 1e-3


class FakeCurobo:
    def __init__(self, q0=FRIDGE_START):
        self.urdf = URDF.read_text()
        self.fk = Chain(self.urdf)
        self.q, self.gripper_pos, self.estopped = np.asarray(q0, float), 0.0, False
        self.worlds = []  # every world pushed: its obstacle dicts (or the name, for a named world)
        self.world_calls = []  # (boxes, even_if_cancelled, deadline)
        self.sent = []  # execute_joint_trajectory's keyword arguments, per trajectory
        self.grips = []  # (position, force, speed)
        self.blends = []  # (number of legs, radii, speed scales, holds)
        self.pose_goals = []  # (pos, the world it was planned in)
        self.unreachable = lambda pos, quat, obstacles: False
        self.start_blocked = False
        self.blend_fails = False

    # -- state --
    def get_state(self):
        p, quat = self.fk.pose(self.q)
        return {
            "position": list(self.q),
            "ee_pos": [*p, *quat],
            "gripper_pos": self.gripper_pos,
            "effort": [0.0] * 7,
            "velocity": [0.0] * 7,
        }

    def robot_description(self):
        return self.urdf

    def control_status(self):  # base_drive watches it for the arm's e-stop
        return types.SimpleNamespace(estopped=self.estopped)

    # -- the planner --
    def _to(self, start, q_goal):
        t, q, qd = planning.timed(np.asarray(start, float), np.asarray([q_goal], float))
        return Plan(True, "", t, q, qd)

    def plan_to_pose(self, pos, quat, start_joints, hold=0, *, deadline=None):
        obstacles = self.worlds[-1] if self.worlds else []
        self.pose_goals.append((np.asarray(pos, float), obstacles))
        if self.start_blocked:
            return Plan(
                False,
                "MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION: the start state collides",
            )
        if self.unreachable(np.asarray(pos, float), np.asarray(quat, float), obstacles):
            return Plan(False, IK_FAIL)
        if hold:  # as cuRobo keeps a hold (HOLD_LEVEL: the tilt) all the way: along a straight
            # tool path, the hand turning only from the start's orientation to the goal's (about
            # vertical, for a level hold)
            p0, q0 = self.fk.pose(start_joints)
            path, _ = planning.path_poses(planning.Goal(pos, quat, "", [], path="line"), p0, q0)
            qs, q = [], np.asarray(start_joints, float)
            for pp, qq in path:
                q, _ = self.fk.ik(pp, qq, q)
                if q is None:
                    return Plan(False, IK_FAIL)
                qs.append(q)
            t, qq_, qd = planning.timed(np.asarray(start_joints, float), np.asarray(qs))
            return Plan(True, "", t, qq_, qd)
        q, _ = self.fk.ik(pos, quat, start_joints)
        return Plan(False, IK_FAIL) if q is None else self._to(start_joints, q)

    def plan_to_joints(self, q_goal, start_joints, *, deadline=None):
        if np.array_equal(q_goal, start_joints) and not self.start_blocked:
            return self._to(start_joints, q_goal)
        # cuRobo checks a joint goal's start and the goal itself in its world as it does a pose
        # goal's: the same hooks (a test's unreachable / start_blocked, or its own plan_to_pose
        # standing in for cuRobo) apply
        pos, quat = self.fk.pose(np.asarray(q_goal, float))
        if "plan_to_pose" in self.__dict__:  # a test's stand-in
            res = self.plan_to_pose(pos, quat, start_joints)
            if not res.success:
                return res
        obstacles = self.worlds[-1] if self.worlds else []
        if self.start_blocked:
            return Plan(
                False,
                "MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION: the start state collides",
            )
        if self.unreachable(np.asarray(pos, float), np.asarray(quat, float), obstacles):
            return Plan(False, IK_FAIL)
        return self._to(start_joints, q_goal)

    def blend(
        self,
        legs,
        blend_radius,
        speed_scale=None,
        hold=None,
        hold_orientation=None,
        *,
        deadline=None,
    ):
        legs = list(legs)
        self.blends.append((len(legs), list(blend_radius), speed_scale, hold))
        if self.blend_fails:
            return Plan(False, "BAD_LEG: the fake refuses")
        q = np.vstack([legs[0].q] + [leg.q[1:] for leg in legs[1:]])
        if self.start_blocked and np.allclose(q[0], self.q, atol=1e-9):
            # cuRobo checks a blend's first state in its world as it does a plan's start
            return Plan(
                False,
                "MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION: the start state collides",
            )
        t = (np.arange(len(q)) + 1) * 0.02
        qd = np.gradient(q, t, axis=0)
        qd[0] = qd[-1] = 0.0
        return Plan(True, "", t, q, qd, corner_m=np.zeros(len(legs) - 1))

    def set_obstacles(self, boxes, *, even_if_cancelled=False, deadline=None):
        self.world_calls.append((boxes, even_if_cancelled, deadline))
        self.worlds.append(
            [dict(box, name=box["name"].removeprefix(OBSTACLE_PREFIX)) for box in boxes]
        )
        return True, ""

    # -- the driver --
    def execute_joint_trajectory(self, names, points, **kw):
        points = list(points)
        assert (
            np.degrees(np.max(np.abs(np.asarray(points[0][1]) - self.q))) < 1.0
        ), "starts away from the arm"
        self.sent.append(kw)
        self.q = np.asarray(points[-1][1], float)
        return types.SimpleNamespace(error_code=0, error_string="", final_error=np.zeros(7))

    def gripper(self, position, timeout_s=4.0, force=None, *, speed=None, open_threshold=None):
        self.grips.append((position, force, speed))
        self.gripper_pos = 0.8 if position > 0.5 else 0.0
        return True if open_threshold is None else self.gripper_pos <= open_threshold


def _events_now(events, on_error):
    """planning._timed_events for the tests: every event at once, in order (the fake arm takes no
    time)."""
    for _, fn in sorted(events, key=lambda e: e[0]):
        fn()
    return types.SimpleNamespace(join=lambda timeout=None: None, cancel=lambda: None)


@pytest.fixture(params=constants.GRASPS)
def fridge(request, tmp_path, monkeypatch):
    """The fridge configured for the 30-deg mount and each grasp in turn (constants.GRASPS: the side
    grasp, the branch's default, then the front), its detection the handle at HANDLE on a door
    square to the arm, the fake planner and arm at the Fridge pose: (arm, planner, world). Every
    module constant restored afterwards."""
    saved = [dict(vars(m)) for m in (dc, shared, constants, world, motion)]
    from fridge_hook import open_door

    open_door.configure(tmp_path, 30, grasp=request.param)
    shared.configure(HANDLE_SOURCE="depth")
    monkeypatch.setattr(
        shared,
        "detect_handle",
        lambda: (HANDLE.copy(), HANDLE_QUAT, NORMAL.copy(), None, None, None),
    )
    monkeypatch.setattr(planning, "_timed_events", _events_now)
    dc.set_camera(type("NoFrames", (), {"grab": lambda self: None})())
    arm = FakeCurobo()
    planner_world = PlannerWorld(arm)
    yield arm, Planner(arm, planner_world, arm.fk), planner_world
    dc.set_camera(None)
    for m, v in zip((dc, shared, constants, world, motion), saved, strict=True):
        vars(m).update(v)
