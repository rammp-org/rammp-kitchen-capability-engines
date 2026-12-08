"""The microwave's door planned through door_common, dry, in the sim: a shared change that harms
it shows up here.

CI starts capabilities in mock mode only, so nothing else runs this planning code. The door is a
real recorded door file (10-24).
"""

import json
import os
import signal
import time

import numpy as np
import pytest
from door_common import close_door, open_door
from door_common import common as dc
from microwave import open_door as microwave_open

from capability_engine import sim
from capability_engine.arm_messages import Plan

HANDLE_QUAT = np.array([-0.5, 0.5, 0.5, -0.5])
MICROWAVE_DOOR = {
    "closed_normal": [-0.9998242162892161, 0.01874930723133269, 0.0],
    "closed_grasp_pos": [0.795407417267638, -0.19243639528962211, 0.26055629510592393],
    "closed_handle": [0.8433989796495204, -0.19333636203672608, 0.26055629510592393],
    "door_z": [0.13539826826136991, 0.40185965793508877],
    "hinge": [0.879997694735208, 0.13497556172597747, 0.2593880762812125],
    "hinge_pivot": [0.8983214551036536, 0.15554629533022274, 0.2593880762812125],
    "open_sign": -1.0,
}
KINOVA_HOME = np.radians((0.0, 15.0, 180.0, -130.0, 0.0, 55.0, 90.0))


def _detection(door):
    return {
        "h_raw": np.array(door["closed_handle"]),
        "orient": HANDLE_QUAT,
        "n": np.array(door["closed_normal"]),
        "hinge": np.array(door["hinge_pivot"]),
        "hinge_seen": np.array(door["hinge"]),
        "door_z": np.array(door["door_z"]),
    }


class _Hand:
    """A resting arm at joints `q`, for a dry run: nothing here can move."""

    def __init__(self, scene, rb, q):
        pos, quat = sim.tool_pose(scene, rb, q)
        self.state = {"position": list(q), "ee_pos": [*pos, *quat], "gripper_pos": 0.0}

    def get_state(self):
        return self.state


@pytest.fixture
def door_sim(tmp_path):
    """The sim on the driver's model, door_common configured for the microwave, every constant
    restored afterwards."""
    saved = dict(vars(dc)), dict(vars(open_door))
    sim.reset_for_tests()
    scene, rb = sim.make_sim("/fixtures/urdf/dojo.urdf")
    microwave_open.configure(tmp_path)
    yield scene, rb
    sim.reset_for_tests()
    vars(dc).update(saved[0])
    vars(open_door).update(saved[1])


def test_microwave_open_plans(door_sim):
    scene, rb = door_sim
    # the push-open is all cuRobo's (asked of the planner; the test image has none): unchecked here
    plan, why = open_door.plan_open(
        scene, rb, _detection(MICROWAVE_DOOR), KINOVA_HOME, 50, 45, microwave_open.PushOpen(None)
    )
    assert why is None
    assert plan["swing"] == 50
    assert plan["after"] == "push-open: not checked (no cuRobo)"


def test_microwave_open_plans_the_same_in_parallel(door_sim, monkeypatch):
    scene, rb = door_sim
    door = _detection(MICROWAVE_DOOR)
    args = (scene, rb, door, KINOVA_HOME, 50, 45, microwave_open.PushOpen(None))
    serial, _ = open_door.plan_open(*args)
    monkeypatch.setattr(open_door, "PLAN_WORKERS", 4)
    parallel, why = open_door.plan_open(*args)
    assert why is None
    for k in ("pitch", "side", "swing", "standoff", "margin"):
        assert parallel[k] == serial[k]
    for k in ("q_pre", "leg", "arc"):
        np.testing.assert_array_equal(np.asarray(parallel[k]), np.asarray(serial[k]))


class _Cancelled(Exception):
    pass


def _open_args(door_sim):
    return (
        *door_sim,
        _detection(MICROWAVE_DOOR),
        KINOVA_HOME,
        50,
        45,
        microwave_open.PushOpen(None),
    )


def test_a_cancel_stops_the_parallel_search_though_its_workers_are_stuck(door_sim, monkeypatch):
    t0 = time.monotonic()

    def cancelled_after_a_moment():
        if time.monotonic() - t0 > 0.5:  # the workers have their tilts by now
            raise _Cancelled

    monkeypatch.setattr(open_door, "PLAN_WORKERS", 4)
    monkeypatch.setattr(open_door, "_tilt_candidates", lambda **kw: time.sleep(30))
    monkeypatch.setattr(open_door, "CHECKPOINT", cancelled_after_a_moment)
    # as in the node: the workers are forked with a SIGTERM handler that doesn't exit
    # (engine.main's node.stop)
    node_handler = signal.signal(signal.SIGTERM, lambda *_: None)
    try:
        with pytest.raises(_Cancelled):
            open_door.plan_open(*_open_args(door_sim))
    finally:
        signal.signal(signal.SIGTERM, node_handler)
    assert time.monotonic() - t0 < 5.0


def test_a_parallel_search_that_loses_its_workers_is_refused(door_sim, monkeypatch):
    monkeypatch.setattr(open_door, "PLAN_WORKERS", 4)
    monkeypatch.setattr(open_door, "PLAN_RESULT_TIMEOUT_S", 1.0)
    monkeypatch.setattr(open_door, "_tilt_candidates", lambda **kw: os._exit(1))
    t0 = time.monotonic()
    with pytest.raises(dc.Refused, match="stopped answering"):
        open_door.plan_open(*_open_args(door_sim))
    assert time.monotonic() - t0 < 10.0


def test_chair_boxes_are_the_planners_with_its_padding():
    boxes = {name: (centre, half) for name, centre, half in dc.load_chair_boxes()}
    # gen_1_5's (11-18, from its 3D scan; 11-19: the occupant's thighs and legs 14 in wide):
    # 16 platform, 17 seat, 4 person (hips, lap, legs, torso)
    assert len(boxes) == 37
    centre, half = boxes["person/torso"]
    # 11-07: 0.2032 m back, the arm moved 8 in forward on the chair
    assert centre == (-0.31900, -0.35075, 0.70485)
    assert half == pytest.approx([0.2318 / 2 + 0.02, 0.4827 / 2 + 0.02, 0.7749 / 2 + 0.02])


def test_chair_refuses_the_arm_but_not_its_base_and_shoulder():
    sim.reset_for_tests()
    try:
        scene, rb = sim.make_sim("/fixtures/urdf/flatbot.urdf")
        q = KINOVA_HOME
        tool = sim.tool_pose(scene, rb, q)[0]
        half = [0.05, 0.05, 0.05]
        dc.enable_chair_collision([("at the tool", tuple(tool), half)])
        assert "at the tool" in sim.keep_out_message(rb, q)
        sim.reset_for_tests()
        scene, rb = sim.make_sim("/fixtures/urdf/flatbot.urdf")
        dc.enable_chair_collision([("at the base", (0.0, 0.0, 0.05), half)])
        assert sim.keep_out_message(rb, q) is None
    finally:
        sim.reset_for_tests()


class _Planner:
    """plan_to_joints as a fake: every leg's plan is `samples(start, goal)`."""

    def __init__(self, samples=None, fail_leg=None):
        self.samples, self.fail_leg, self.legs = samples, fail_leg, 0

    def plan_to_joints(self, goal, start):
        self.legs += 1
        if self.legs == self.fail_leg:
            return Plan(False, "no path")
        q = np.linspace(start, goal, 5) if self.samples is None else self.samples(start, goal)
        return Plan(True, "ok", q=np.asarray(q))


PATH = [np.full(7, 0.05 * k) for k in range(1, 10)]


@pytest.fixture
def curobo_paths(monkeypatch):
    monkeypatch.setattr(open_door, "CUROBO_PATHS", True)


def test_only_the_microwave_runs_its_paths_through_curobo(door_sim):
    assert open_door.CUROBO_PATHS
    assert open_door._sent_keep_out(np.zeros(7), PATH, None) is None


def test_curobo_paths_are_off_by_default(monkeypatch):
    monkeypatch.setattr(open_door, "CUROBO_PATHS", False)
    planner = _Planner(fail_leg=1)
    assert open_door._check_curobo_path(planner, np.zeros(7), PATH, "the swing") is None


def test_curobo_gets_every_fourth_waypoint_and_the_last():
    knots = open_door.curobo_knots(PATH)
    assert [k[0] for k in knots] == pytest.approx([0.2, 0.4, 0.45])


def test_curobo_passes_every_target_but_the_last_without_stopping():
    sent = {}

    class _Arm:
        def go_to_joint_configs(self, targets, label, **kw):
            sent["targets"] = targets
            return True

    assert dc.through_curobo_knots(_Arm(), PATH[:3], "three")
    assert [t.blend_radius for t in sent["targets"]] == [dc.CUROBO_BLEND_M, dc.CUROBO_BLEND_M, 0.0]


def test_curobo_path_passes_a_direct_plan(curobo_paths):
    assert open_door._check_curobo_path(_Planner(), np.zeros(7), PATH, "the swing") is None


def test_curobo_path_refuses_a_leg_it_cant_plan(curobo_paths):
    why = open_door._check_curobo_path(_Planner(fail_leg=2), np.zeros(7), PATH, "the swing")
    assert "leg 2" in why and "no path" in why


def test_curobo_path_refuses_a_detour(curobo_paths):
    loop = lambda start, goal: [start, start + 1.0, goal]  # noqa: E731
    why = open_door._check_curobo_path(_Planner(loop), np.zeros(7), PATH, "the swing")
    assert "detour" in why


def test_curobo_path_is_not_checked_without_a_planner(curobo_paths):
    assert open_door._check_curobo_path(object(), np.zeros(7), PATH, "the swing") is None


def test_microwave_close_plans(door_sim, tmp_path):
    scene, rb = door_sim
    dc.DOOR_FILE.write_text(json.dumps({**MICROWAVE_DOOR, "door_open_deg": 90.0}))
    hand = _Hand(scene, rb, dc.load_park())
    args = close_door.close_args(False, route_over=True, keep_orientation=True)
    assert close_door.push_close(hand, args)


def test_keep_out_is_off_until_enabled_and_refuses_when_enabled(door_sim):
    scene, rb = door_sim
    assert not sim.keep_out_enabled()
    behind = sim.tool_pose(scene, rb, np.radians((-135.0, 15.0, 180.0, -130.0, 0.0, 55.0, 90.0)))
    assert sim.solve_ik(scene, rb, *behind, KINOVA_HOME)[1] != sim.KEEP_OUT_ERR
    dc.enable_keep_out(0.0)
    assert sim.keep_out_enabled()
    assert sim.solve_ik(scene, rb, *behind, KINOVA_HOME)[1] == sim.KEEP_OUT_ERR


def test_configure_refuses_what_is_not_a_constant_and_what_is_missing(door_sim):
    with pytest.raises(ValueError, match="unknown"):
        open_door.configure(GRIP_EXTT=0.1)
    with pytest.raises(ValueError, match="missing"):
        open_door.configure(GRIP_EXT=None)


def test_a_missing_capability_value_fails_rather_than_borrowing_the_microwaves():
    assert dc.PARK_JOINTS is None
    with pytest.raises(dc.Refused, match="PARK_JOINTS"):
        dc.load_park()


class _Refusing:
    """plan_to_pose answering each ask with the next of `messages` (the last repeats)."""

    def __init__(self, *messages):
        self.messages, self.asks = list(messages), 0

    def plan_to_pose(self, pos, quat, start, hold=0):
        self.asks += 1
        return Plan(False, self.messages[min(self.asks, len(self.messages)) - 1])


OVER = (
    "LIBRARY_VALIDATION_FAILED: plan rejected by post-validation: "
    "arm_joint_1 acceleration {} > limit 25.000 rad/s^2"
)
IK_FAIL = "MotionGenStatus.IK_FAIL: no collision-free joint solution AT the goal"


@pytest.mark.parametrize(
    ("messages", "asks"),
    [
        ([IK_FAIL], 1),  # not re-asked
        ([OVER.format("28.463")], 2),  # the same over-limit refusal twice: no more asks
        ([OVER.format(f"{26 + k / 10:.3f}") for k in range(6)], 6),  # plans that vary: every ask
    ],
)
def test_pose_plan_problem_stops_re_asking_what_wont_change(messages, asks):
    ai = _Refusing(*messages)
    pl, why = dc.pose_plan_problem(ai, np.zeros(7), [0.5, 0.0, 0.4], [0, 0, 0, 1], tries=2)
    assert not pl.success and why.startswith("cuRobo can't plan it")
    assert ai.asks == asks


def test_the_view_pose_follows_the_door_in_the_fixed_views_shape(door_sim):
    scene, rb = door_sim
    q_ref = np.radians(microwave_open.VIEW_JOINTS_DEG)
    pos_ref, _ = sim.tool_pose(scene, rb, q_ref)
    shift = np.array(
        [0.04, -0.07, 0.0]
    )  # 12-03: the microwave stood 4 cm further out and 7 cm toward the user
    q, pos = microwave_open._following_view(
        object(), scene, rb, microwave_open.VIEW_REF_FACE + shift
    )
    np.testing.assert_allclose(pos, np.asarray(pos_ref) + shift, atol=1e-9)
    np.testing.assert_allclose(sim.tool_pose(scene, rb, q)[0], pos, atol=2e-3)
    assert np.degrees(np.max(np.abs(q - q_ref))) < microwave_open.VIEW_FOLLOW_MAX_JOINT_DEG


def test_a_door_far_from_where_the_view_was_set_keeps_the_fixed_view(door_sim):
    scene, rb = door_sim
    far = microwave_open.VIEW_REF_FACE + [microwave_open.VIEW_FOLLOW_MAX_SHIFT_M + 0.05, 0.0, 0.0]
    assert microwave_open._following_view(object(), scene, rb, far) is None


def test_the_door_seen_before_is_reused_from_the_fixed_view_the_open_ends_at(door_sim, monkeypatch):
    scene, rb = door_sim
    face = microwave_open.VIEW_REF_FACE + [0.04, -0.07, 0.0]  # the view moves 8 cm with it
    q_view, p_view = microwave_open._following_view(object(), scene, rb, face)
    seen = dict(t=time.time(), face=face, n=np.array([-1.0, 0.0, 0.0]), box=None, p_view=p_view)
    monkeypatch.setattr(microwave_open, "SCENE_DOOR", seen)
    monkeypatch.setattr(dc, "camera", lambda: type("Camera", (), {"box_topic": ""})())

    def looked():
        raise AssertionError("looked for the door with the arm in the scene camera's way")

    monkeypatch.setattr(microwave_open, "_detected_face", looked)
    at_fixed_view = _Hand(scene, rb, np.radians(microwave_open.VIEW_JOINTS_DEG))
    q, p = microwave_open.plan_view(at_fixed_view, scene, rb)
    np.testing.assert_allclose(q, q_view)
    assert microwave_open.SCENE_DOOR is seen


class _Blender:
    """An arm whose blend() answers `result`."""

    def __init__(self, result):
        self.result = result

    def blend(self, legs, radius, **kw):
        return self.result


def _push_blend_run(monkeypatch, blended):
    """What _run_push_blended runs for two checked moves and the return to the view pose, when the
    planner's blend of them is `blended`."""
    ran = []
    leg = Plan(True, "ok", q=np.zeros((2, 7)))
    moves = [("over", None, None, 0, True), ("down", None, None, 0, True)]
    monkeypatch.setattr(microwave_open, "_push_moves", lambda P: moves)
    monkeypatch.setattr(microwave_open, "_settled_off", lambda ai, q: 0.0)
    monkeypatch.setattr(microwave_open, "_run_push_exact", lambda ai, P, lb, *a: ran.append(lb))
    monkeypatch.setattr(dc, "free_move_problem", lambda *a, **kw: (leg, ""))
    monkeypatch.setattr(dc, "run_checked_plan", lambda *a: ran.append("blend") or True)
    monkeypatch.setattr(dc, "checked_curobo_move", lambda *a, **kw: ran.append("view") or True)
    microwave_open._run_push_blended(
        _Blender(blended),
        None,
        [("over", leg), ("down", leg)],
        ("over", "down"),
        {},
        None,
        end=np.zeros(7),
        end_label="to the view pose",
    )
    return ran


def test_the_push_opens_blend_runs_as_one_motion_to_the_view_pose(door_sim, monkeypatch):
    blended = Plan(True, "ok", q=np.zeros((4, 7)), corner_m=np.array([0.02, 0.02]))
    assert _push_blend_run(monkeypatch, blended) == ["blend"]


def test_a_refused_blend_runs_move_by_move_and_still_ends_at_the_view_pose(door_sim, monkeypatch):
    assert _push_blend_run(monkeypatch, Plan(False, "no")) == ["over", "down", "view"]


def test_a_blend_under_the_floor_isnt_run(door_sim, monkeypatch):
    monkeypatch.setattr(dc, "FREE_MOVE_MIN_Z", 10.0)  # every sample is under it
    blended = Plan(True, "ok", q=np.zeros((4, 7)), corner_m=np.array([0.02, 0.02]))
    assert _push_blend_run(monkeypatch, blended) == ["over", "down", "view"]
