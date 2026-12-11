"""The microwave's door planned through door_common, dry, in the sim: a shared change that harms
it shows up here.

CI starts capabilities in mock mode only, so nothing else runs this planning code. The door is a
real recorded door file (10-24).
"""

import contextlib
import json
import os
import signal
import threading
import time
from types import SimpleNamespace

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
    # 16 platform, 17 seat, 4 person (hips, lap, legs, torso); rammp-deployments d69e54a:
    # the seat's scan_05 replaced by the armrest and its bracket (18 seat)
    assert len(boxes) == 38
    assert {"seat/armrest", "seat/armrest_bracket"} <= boxes.keys() and "seat/scan_05" not in boxes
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
    """An arm whose blend() answers `result`; `legs`: how many it was last asked to join."""

    def __init__(self, result):
        self.result, self.legs = result, None

    def blend(self, legs, radius, **kw):
        self.legs = len(legs)
        return self.result


def _push_blend_run(monkeypatch, blended, door_in_world=True, no_plan_to=(), **kw):
    """What _run_push_blended runs for two checked moves and the way home, when the planner's blend
    of them is `blended` and cuRobo can't plan from the joints `no_plan_to` are told apart by
    (first joint, deg): (what ran, how many legs the blend joined)."""
    ran = []
    leg = Plan(True, "ok", q=np.zeros((2, 7)))
    moves = [("over", None, None, 0, True), ("down", None, None, 0, True)]

    @contextlib.contextmanager
    def door_in_curobo(ai, boxes, label):
        yield door_in_world

    monkeypatch.setattr(microwave_open, "_push_moves", lambda P: moves)
    monkeypatch.setattr(microwave_open, "_settled_off", lambda ai, q: 0.0)
    monkeypatch.setattr(microwave_open, "_run_push_exact", lambda ai, P, lb, *a: ran.append(lb))
    monkeypatch.setattr(microwave_open, "_door_boxes", lambda: [])
    monkeypatch.setattr(dc, "door_in_curobo", door_in_curobo)

    def free_move_problem(ai, start, goal, **kw):
        way = (round(float(np.degrees(start[0]))), round(float(np.degrees(goal[0]))))
        return (
            (None, "no plan")
            if way in no_plan_to
            else (Plan(True, "ok", q=np.array([start, goal])), "")
        )

    monkeypatch.setattr(dc, "free_move_problem", free_move_problem)
    monkeypatch.setattr(
        dc,
        "run_checked_plan",
        lambda ai, pl, label, *a: ran.append("home" if label.endswith(": to 'home'") else "blend")
        or True,
    )
    monkeypatch.setattr(
        microwave_open, "HOME_JOINTS", np.radians([27.0, -115, 179, -125, 4, -68, 73])
    )
    arm = _Blender(blended)
    ok = microwave_open._run_push_blended(
        arm, None, [("over", leg), ("down", leg)], ("over", "down"), {}, None, home=True, **kw
    )
    assert ok is bool(ran)  # False only where nothing moved
    return ran, arm.legs


def test_the_way_back_from_the_door_runs_on_home_as_one_motion(door_sim, monkeypatch):
    blended = Plan(True, "ok", q=np.zeros((4, 7)), corner_m=np.array([0.02, 0.02]))
    assert _push_blend_run(monkeypatch, blended) == (["blend"], 3)


def test_the_way_home_goes_by_the_view_pose_where_it_cant_be_planned_straight(
    door_sim, monkeypatch
):
    blended = Plan(True, "ok", q=np.zeros((4, 7)), corner_m=np.array([0.02, 0.02, 0.02]))
    assert _push_blend_run(monkeypatch, blended, no_plan_to=[(0, 27)]) == (["blend"], 4)


def test_home_isnt_in_the_blend_when_neither_way_there_can_be_planned(door_sim, monkeypatch):
    blended = Plan(True, "ok", q=np.zeros((4, 7)), corner_m=np.array([0.02]))
    view = round(microwave_open.VIEW_JOINTS_DEG[0])
    assert _push_blend_run(monkeypatch, blended, no_plan_to=[(0, 27), (view, 27)]) == (["blend"], 2)


def test_nothing_runs_when_only_the_way_home_is_wanted_and_there_is_none(door_sim, monkeypatch):
    blended = Plan(True, "ok", q=np.zeros((4, 7)), corner_m=np.array([0.02, 0.02]))
    view = round(microwave_open.VIEW_JOINTS_DEG[0])
    none = [(0, 27), (view, 27)]
    assert _push_blend_run(monkeypatch, blended, no_plan_to=none, only_home=True) == ([], None)
    assert _push_blend_run(monkeypatch, blended, only_home=True) == (["blend"], 3)


def test_home_isnt_in_the_blend_without_the_door_in_curobos_world(door_sim, monkeypatch):
    blended = Plan(True, "ok", q=np.zeros((4, 7)), corner_m=np.array([0.02]))
    assert _push_blend_run(monkeypatch, blended, door_in_world=False) == (["blend"], 2)


def test_a_refused_blend_runs_move_by_move_and_on_home(door_sim, monkeypatch):
    assert _push_blend_run(monkeypatch, Plan(False, "no"))[0] == ["over", "down", "home"]


def test_a_refused_blend_leaves_home_to_the_preset_with_the_arm_off_its_way_there(
    door_sim, monkeypatch
):
    ran = []
    monkeypatch.setattr(microwave_open, "_run_push_exact", lambda ai, P, lb, *a: ran.append(lb))
    monkeypatch.setattr(microwave_open, "_push_moves", lambda P: [("over", None, None, 0, True)])
    monkeypatch.setattr(
        microwave_open, "_way_home", lambda ai, q: ([Plan(True, "ok", q=np.zeros((2, 7)))], "")
    )
    monkeypatch.setattr(microwave_open, "_settled_off", lambda ai, q: 5.0)
    monkeypatch.setattr(dc, "run_checked_plan", lambda *a: ran.append("ran a plan") or True)
    monkeypatch.setattr(microwave_open, "HOME_JOINTS", np.zeros(7))
    leg = Plan(True, "ok", q=np.zeros((2, 7)))
    microwave_open._run_push_blended(
        _Blender(None), None, [("over", leg)], ("over",), {}, None, home=True
    )
    assert ran == ["over"]


def test_a_blend_under_the_floor_isnt_run(door_sim, monkeypatch):
    monkeypatch.setattr(dc, "FREE_MOVE_MIN_Z", 10.0)  # every sample is under it
    blended = Plan(True, "ok", q=np.zeros((4, 7)), corner_m=np.array([0.02, 0.02]))
    assert _push_blend_run(monkeypatch, blended)[0] == ["over", "down", "home"]


@pytest.mark.parametrize("home_from_the_door", [True, False])
def test_the_push_opens_free_moves_blend_in_position_control_round_the_push(
    door_sim, monkeypatch, home_from_the_door
):
    """Off the handle and the push exactly, under the grasp's gains; the way in and the way back to
    home a blend each without them, the door said to be open after the push. The way back is off
    the door and straight home (12-08, the user); up and back over the door first only where
    there is no way home from behind it."""
    ran = []

    class Arm:
        def gripper(self, position, **kw):
            pass

        def get_state(self):
            return {"gripper_pos": 0.0}

    monkeypatch.setattr(
        microwave_open,
        "_run_push_exact",
        lambda ai, P, lb, pl, speed, held: ran.append((lb, speed, held)),
    )
    monkeypatch.setattr(
        microwave_open,
        "_run_push_blended",
        lambda ai, P, plans, labels, speeds, held, home=False, ahead=None, only_home=False: (
            ran.append((labels, speeds, held, home)) or home_from_the_door or not only_home
        ),
    )
    monkeypatch.setattr(microwave_open, "save_door_geometry", lambda **kw: None)
    monkeypatch.setattr(microwave_open, "_pushed_open_deg", lambda P: 90.0)
    monkeypatch.setattr(dc, "gripper_on_the_move", lambda *a, **kw: lambda: None)
    monkeypatch.setattr(open_door, "GRASPED_GAINS", {"kq": (400.0,) * 7, "zeta": 1.0})
    labels = [lb for group in microwave_open.PUSH_BLENDED for lb in group]
    labels += ["back off the handle", "push open"]
    microwave_open._run_push_plans(
        Arm(), None, [(lb, None) for lb in labels], {}, None, lambda: ran.append("opened")
    )
    push_speed = microwave_open.rammp_arm.GO_TO_SPEED_SCALE * microwave_open.PUSH_OPEN_SPEED_SCALE
    over = microwave_open.rammp_arm.GO_TO_SPEED_SCALE * microwave_open.PUSH_OVER_SPEED_SCALE
    held = {"kq": (400.0,) * 7, "zeta": 1.0}
    way_in = ("up and back", "over the door", "down inside the door")
    assert ran == [
        ("back off the handle", None, held),
        (way_in, dict.fromkeys(way_in, over), None, False),  # position control, slower
        ("push open", push_speed, held),
        "opened",
        (("back off the door",), {}, None, True),
        *([] if home_from_the_door else [(microwave_open.PUSH_BLENDED[1], {}, None, True)]),
    ]


def _way_in_run(monkeypatch, blended, back_off=lambda: None):
    """_run_push_plans for an arm whose planner answers `blended`; `back_off()` runs as the move off
    the handle: (what ran in order, the radii the blend was asked with)."""
    ran, asked = [], threading.Event()

    class Arm:
        radii = []

        def gripper(self, position, **kw):
            pass

        def get_state(self):
            return {"gripper_pos": 0.0}

        def blend(self, legs, radius, **kw):
            self.radii.append(list(radius))
            ran.append("blend asked")
            asked.set()
            return blended

    def exact(ai, P, lb, *a):
        if lb == "back off the handle":
            assert asked.wait(5.0), "the blend wasn't asked while the hand backed off"
            back_off()
        ran.append(lb)

    labels = [lb for group in microwave_open.PUSH_BLENDED for lb in group]
    labels += ["back off the handle", "push open"]
    leg = Plan(True, "ok", q=np.zeros((2, 7)))
    monkeypatch.setattr(
        microwave_open, "_push_moves", lambda P: [(lb, None, None, 0, True) for lb in labels]
    )
    monkeypatch.setattr(microwave_open, "_settled_off", lambda ai, q: 0.0)
    monkeypatch.setattr(microwave_open, "_run_push_exact", exact)
    monkeypatch.setattr(microwave_open, "HOME_JOINTS", None)
    monkeypatch.setattr(microwave_open, "save_door_geometry", lambda **kw: None)
    monkeypatch.setattr(microwave_open, "_pushed_open_deg", lambda P: 90.0)
    monkeypatch.setattr(dc, "gripper_on_the_move", lambda *a, **kw: lambda: None)
    monkeypatch.setattr(
        dc, "run_checked_plan", lambda ai, pl, label, *a: ran.append("blend run") or True
    )
    arm = Arm()
    try:
        microwave_open._run_push_plans(arm, None, [(lb, leg) for lb in labels], None, None)
    except RuntimeError as e:
        ran.append(str(e))
    return ran, arm.radii


def test_the_way_ins_blend_is_asked_while_the_hand_backs_off_the_handle(door_sim, monkeypatch):
    blended = Plan(True, "ok", q=np.zeros((4, 7)), corner_m=np.array([0.03, 0.03]))
    ran, radii = _way_in_run(monkeypatch, blended)
    assert ran == ["blend asked", "back off the handle", "blend run", "push open"] + [
        "blend asked",
        "blend run",
    ]
    # the way in at its own radius, asked once; the way back at PUSH_BLEND_M
    assert radii == [[microwave_open.PUSH_OVER_BLEND_M] * 2, [microwave_open.PUSH_BLEND_M] * 2]


def test_a_way_in_the_planner_wont_blend_runs_move_by_move(door_sim, monkeypatch):
    ran, _ = _way_in_run(monkeypatch, Plan(False, "no"))
    way_in = list(microwave_open.PUSH_BLENDED[0])
    assert ran[:6] == ["blend asked", "back off the handle", *way_in, "push open"]


def test_a_back_off_that_stops_waits_for_the_blend_asked_ahead(door_sim, monkeypatch):
    def stops():
        raise RuntimeError("the back-off stopped")

    blended = Plan(True, "ok", q=np.zeros((4, 7)), corner_m=np.array([0.03, 0.03]))
    assert _way_in_run(monkeypatch, blended, stops)[0] == ["blend asked", "the back-off stopped"]
    assert not [t for t in threading.enumerate() if t.name.startswith("blend: ")]


class _Clock:
    """microwave_open's time: sleep() moves it on, nothing waits."""

    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now

    def sleep(self, s):
        self.now += s


class _Drifting:
    """An arm `off_deg` from zero on its first joint, closing on it at `deg_s` by `clock`."""

    def __init__(self, clock, off_deg, deg_s):
        self.clock, self.off_deg, self.deg_s = clock, off_deg, deg_s

    def raw_joints(self):
        q = np.zeros(7)
        q[0] = np.radians(max(self.off_deg - self.deg_s * self.clock.now, 0.0))
        return q


def test_an_arm_at_rest_off_the_start_isnt_waited_for(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(microwave_open, "time", clock)
    off = microwave_open._settled_off(_Drifting(clock, 1.5, 0.0), np.zeros(7))
    assert off == pytest.approx(1.5)
    assert clock.now == pytest.approx(microwave_open.PUSH_STILL_S, abs=0.05)


def test_an_arm_still_catching_up_is_waited_for(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(microwave_open, "time", clock)
    off = microwave_open._settled_off(_Drifting(clock, 4.0, 5.0), np.zeros(7))
    assert off <= microwave_open.PUSH_SETTLE_DEG
    assert clock.now == pytest.approx(0.6, abs=0.05)  # 3 deg at 5 deg/s


class _Asked(open_door.AfterSwing):
    """What follows the swing refused for every candidate, each one asked noted; `ai`: an arm
    whose free moves cuRobo plans (so a line-up that changes the arm's shape is one it refuses)."""

    def __init__(self, ai=None):
        self.asked = []
        if ai is not None:
            self.ai = ai

    def check(self, scene, rb, geom, cand, explain):
        self.asked.append(cand)
        return False, "refused"


class _FreeMoves:
    raw_joints = plan_to_joints = None


def test_the_line_ups_the_arm_reaches_in_its_shape_are_asked_first(door_sim, monkeypatch):
    monkeypatch.setattr(open_door, "SEARCH_AFTER_SWING_MAX", 1000)  # ask every candidate
    after = _Asked(_FreeMoves())
    open_door.plan_open(*_open_args(door_sim)[:-1], after)
    straight = [c for c in after.asked if c["side"] == 0 and c["swing"] == 50]
    reshapes = [bool(dc.reconfiguration(KINOVA_HOME, c["q_pre"])) for c in straight]
    assert straight == after.asked[: len(straight)]  # the largest swing, the least turn: as before
    assert False in reshapes and True in reshapes
    assert reshapes == sorted(reshapes)  # those that keep the shape, then the others
    keeps = [c["margin"] for c, r in zip(straight, reshapes, strict=True) if not r]
    assert keeps == sorted(keeps, reverse=True)  # each by its margin
    # without cuRobo's free move nothing refuses a change of shape: by margin alone, as before
    plain = _Asked()
    open_door.plan_open(*_open_args(door_sim)[:-1], plain)
    margins = [c["margin"] for c in plain.asked if c["side"] == 0 and c["swing"] == 50]
    assert len(margins) == len(straight) and margins == sorted(margins, reverse=True)


def test_the_angled_grasps_are_searched_only_when_no_straight_one_passes(door_sim, monkeypatch):
    searched, search = [], open_door._search_tilts
    monkeypatch.setattr(
        open_door,
        "_search_tilts",
        lambda tilts, *a: searched.append({side for side, _ in tilts}) or search(tilts, *a),
    )
    plan, why = open_door.plan_open(*_open_args(door_sim))
    assert why is None and searched == [{0}]
    monkeypatch.setattr(open_door, "SEARCH_AFTER_SWING_MAX", 1000)  # ask every candidate
    searched.clear()
    after = _Asked()
    open_door.plan_open(*_open_args(door_sim)[:-1], after)
    assert searched == [{0}, {15, 30}]
    assert len(after.asked) == len({id(c) for c in after.asked})  # each asked once
    assert {c["side"] for c in after.asked} == {0, 15, 30}


def test_curobos_line_up_is_asked_once_for_a_grasp_and_swing(door_sim):
    scene, rb = door_sim
    cand, _ = open_door.plan_open(*_open_args(door_sim))
    cand = {**cand, "standoff": min(open_door.PREGRASP_STANDOFFS), "q0": KINOVA_HOME}
    ai = _Refusing(IK_FAIL)
    first = open_door._CuroboFirst(ai, open_door.AfterSwing())
    assert first._other_approach(scene, rb, cand, "refused") is None
    assert ai.asks == len(
        open_door.PREGRASP_STANDOFFS
    )  # no joints there (IK_FAIL): not asked again
    assert first._other_approach(scene, rb, dict(cand), "refused") is None  # the same grasp
    assert ai.asks == len(open_door.PREGRASP_STANDOFFS)
    ai = _Refusing("PLANNING_FAILED")  # a refusal that may vary: every try, at every standoff
    assert open_door._CuroboFirst(ai, None)._other_approach(scene, rb, cand, "refused") is None
    assert ai.asks == len(open_door.PREGRASP_STANDOFFS) * open_door.CUROBO_LINE_UP_TRIES


def _ramp(start, k):
    """A plan of three samples from joints `start`, each joint `k` hundredths of a radian on."""
    q = np.linspace(start, np.asarray(start) + 0.01 * k, 3)
    return Plan(True, "ok", t=np.array([0.0, 0.5, 1.5]), q=q, qd=np.gradient(q, axis=0))


def test_the_push_open_goes_back_on_the_joints_it_came_by(door_sim, monkeypatch):
    scene, rb = door_sim
    asked = []
    monkeypatch.setattr(
        dc,
        "pose_plan_problem",
        lambda ai, start, *a: (asked.append(1) or _ramp(start, len(asked)), ""),
    )
    q = KINOVA_HOME
    door = {**MICROWAVE_DOOR, "door_open_deg": 50.0}
    ee = np.concatenate(sim.tool_pose(scene, rb, q))
    P, plans, why = microwave_open._plan_push_open(None, door, ee, q)
    by = dict(plans)
    assert why is None and len(asked) == 5 and len(plans) == 8  # the three back moves aren't asked
    for back, there in microwave_open.PUSH_RETRACES.items():
        np.testing.assert_array_equal(by[back].q, by[there].q[::-1])
        np.testing.assert_array_equal(by[back].qd, -by[there].qd[::-1])
        np.testing.assert_allclose(by[back].t, [0.0, 1.0, 1.5])
    for (_, a), (_, b) in zip(
        plans[:-1], plans[1:], strict=True
    ):  # each starts where the last ends
        np.testing.assert_array_equal(a.q[-1], b.q[0])


def _after_swing(
    door_sim,
    monkeypatch,
    hand_off_m=0.01,
    side_m=0.0,
    end_off_deg=0.0,
    out_m=0.0,
    straight=True,
    ahead_off_deg=None,
    asks=None,
):
    """_push_plans_after_swing's (plans, the kept ones, the moves asked afresh) for plans made
    before the grasp with the hand `hand_off_m` from where the swing really ended, when cuRobo's
    new move off the handle goes `side_m` sideways on its way and ends `end_off_deg` off them;
    `out_m`: how much further out from the door the hand really is than planned; `straight`:
    whether cuRobo has a plan to the pose straight back from the real hand. `ahead_off_deg`: the
    move off the handle was asked during the swing from joints this far from where it ended
    (`path` from there); `asks` gets "during the swing" / "after" for each such move checked."""
    scene, rb = door_sim
    q = KINOVA_HOME
    pos, quat = sim.tool_pose(scene, rb, q)
    out = np.array([-1.0, 0.0, 0.0])
    planned = pos + np.array([0.0, hand_off_m, 0.0]) - out * out_m
    P = microwave_open.SimpleNamespace(
        back=planned + out * microwave_open.PUSH_BACK_M, out=out, deg=50.0, sign=-1.0, how="x"
    )
    off = _ramp(q, 1)
    kept = [("back off the handle", off), ("up and back", _ramp(off.q[-1], 2))]
    afresh = []
    path = np.linspace(q, kept[0][1].q[-1] + np.radians(end_off_deg), 5)
    back = np.linspace(0.0, microwave_open.PUSH_BACK_M, 5)
    side = np.array([0.0, side_m, side_m, 0.0, 0.0])  # 2 and 4 cm back: the fingers round the bar
    hand = [pos + out * b + np.array([0.0, sd, 0.0]) for b, sd in zip(back, side, strict=True)]
    joint_moves = []

    def free_move_problem(ai, start, goal, asked=None, **kw):  # the first: onto the kept plans
        if asks is not None and len(joint_moves) == 0:
            asks.append("after" if asked is None else "during the swing")
        joint_moves.append(1)
        if asked is not None:
            return asked, ""
        way = path if len(joint_moves) == 1 else np.linspace(start, goal, 3)
        return Plan(True, "ok", q=way), ""

    monkeypatch.setattr(dc, "free_move_problem", free_move_problem)
    monkeypatch.setattr(
        dc,
        "pose_plan_problem",
        lambda ai, start, *a: (_ramp(start, 3), "") if straight else (None, "no plan"),
    )
    monkeypatch.setattr(  # the hand on the new move: straight back off the handle, but for `side_m`
        microwave_open.sim,
        "tool_pose",
        lambda scene, rb, qk: (hand[int(np.argmin(np.abs(path - qk).sum(axis=1)))], quat),
    )
    monkeypatch.setattr(
        microwave_open, "_plan_push_open", lambda *a: afresh.append(1) or (P, kept, None)
    )
    door = {"door_open_deg": 51.0, "open_sign": -1.0}
    cand = {"push_open": dict(door=door, P=P, plans=kept)}
    if ahead_off_deg is not None:
        cand["push_open"]["ahead"] = (
            q + np.radians(ahead_off_deg),
            lambda: Plan(True, "ok", q=path),
        )
    _, plans, why = microwave_open._push_plans_after_swing(
        _FreeMoves(), door, [*pos, *quat], q, cand
    )
    assert why is None
    return plans, kept, afresh


def test_after_the_swing_only_the_move_off_the_handle_is_planned_again(door_sim, monkeypatch):
    plans, kept, afresh = _after_swing(door_sim, monkeypatch)
    assert not afresh and plans[0][1] is not kept[0][1] and plans[1:] == kept[1:]
    np.testing.assert_array_equal(plans[0][1].q[-1], kept[1][1].q[0])  # the kept ones go on from it


@pytest.mark.parametrize("off_deg, when", [(0.5, "during the swing"), (2.0, "after")])
def test_the_move_off_the_handle_asked_during_the_swing_runs_if_it_ended_there(
    door_sim, monkeypatch, off_deg, when
):
    asks = []
    plans, kept, afresh = _after_swing(door_sim, monkeypatch, ahead_off_deg=off_deg, asks=asks)
    assert asks == [when] and not afresh and plans[1:] == kept[1:]
    assert plans[0][1] is not kept[0][1]


def test_the_gripper_moves_slower_while_the_arm_moves():
    got = []

    class Arm:
        def gripper(self, position, **kw):
            got.append((position, kw))
            return True

    assert dc.gripper_on_the_move(Arm(), 1.0, "x")()
    assert got == [(1.0, {"speed": dc.GRIPPER_ON_THE_MOVE_SPEED})]
    assert dc.GRIPPER_ON_THE_MOVE_SPEED < 0.5  # self.arm's default


def test_a_push_past_the_old_stop_saves_the_door_further_open(monkeypatch):
    """The push 3 cm short of the hinge's y left the door ~90 deg; level with it, 19 cm out from
    the hinge, it turns the door atan(3/19) further."""
    P = SimpleNamespace(
        df=SimpleNamespace(hinge=np.array([0.74, 0.14, 0.3])), pushed=np.array([0.55, 0.14, 0.4])
    )
    monkeypatch.setattr(microwave_open, "PUSH_HINGE_SHORT_M", 0.0)
    assert microwave_open._pushed_open_deg(P) == pytest.approx(90.0 + np.degrees(np.arctan(3 / 19)))
    monkeypatch.setattr(microwave_open, "PUSH_HINGE_SHORT_M", microwave_open.PUSH_DOOR_90_SHORT_M)
    assert microwave_open._pushed_open_deg(P) == pytest.approx(90.0)


def test_the_move_off_the_handle_is_asked_as_the_swing_starts(monkeypatch):
    end, goal = np.full(7, 0.1), np.full(7, 0.2)
    asked, started = [], threading.Event()

    class Arm:
        def plan_to_joints(self, q_goal, start):
            asked.append((float(q_goal[0]), float(start[0])))
            started.set()
            return "plan"

    cand = {"push_open": dict(plans=[("back off the handle", Plan(True, "ok", q=[end, goal]))])}
    microwave_open.PushOpen(Arm()).during_swing(cand, end)
    q_end, wait = cand["push_open"]["ahead"]
    assert wait() == "plan" and asked == [(0.2, 0.1)]
    np.testing.assert_array_equal(q_end, end)
    microwave_open.PushOpen(Arm()).during_swing({"push_open": None}, end)  # nothing kept: none


def test_a_swing_that_ended_elsewhere_has_the_whole_push_open_asked_again(door_sim, monkeypatch):
    plans, kept, afresh = _after_swing(door_sim, monkeypatch, hand_off_m=0.05)
    assert afresh and plans == kept


@pytest.mark.parametrize("fault", [dict(side_m=0.02), dict(end_off_deg=1.0)])
def test_a_move_onto_the_kept_plans_that_doesnt_pass_has_only_the_first_two_asked_again(
    door_sim, monkeypatch, fault
):
    """Sideways round the bar, or ending off the kept plans (12-08: 6 of 10 opens, then all eight
    moves asked again, 7 s holding the handle): straight back from the real hand instead, then
    onto where the kept second move ends."""
    plans, kept, afresh = _after_swing(door_sim, monkeypatch, **fault)
    assert not afresh and len(plans) == len(kept)
    (_, off), (label, up) = plans[:2]
    assert label == kept[1][0] and off is not kept[0][1] and up is not kept[1][1]
    np.testing.assert_array_equal(up.q[0], off.q[-1])
    np.testing.assert_array_equal(up.q[-1], kept[1][1].q[-1])  # the kept ones go on from it


def test_the_whole_push_open_is_asked_again_when_straight_back_cant_be_planned_either(
    door_sim, monkeypatch
):
    plans, kept, afresh = _after_swing(door_sim, monkeypatch, side_m=0.02, straight=False)
    assert afresh and plans == kept


def test_plans_made_for_a_handle_further_in_arent_kept(door_sim, monkeypatch):
    """They turn the hand down 8 cm back from the planned handle: 6 cm from one 2 cm further out."""
    plans, kept, afresh = _after_swing(door_sim, monkeypatch, hand_off_m=0.0, out_m=0.02)
    assert afresh and plans == kept
    plans, kept, afresh = _after_swing(door_sim, monkeypatch, hand_off_m=0.0, out_m=-0.02)
    assert not afresh  # further in: the kept moves start further back from it


def test_a_way_back_that_swings_a_joint_wide_is_asked_of_curobo(door_sim, monkeypatch):
    """There, 0 -> -30 -> +20 deg is 10 past a straight move; back, it is 30: its own plan is
    asked."""
    scene, rb = door_sim
    asked = []

    def plan(ai, start, *a):
        asked.append(1)
        pl = _ramp(start, len(asked))
        if len(asked) == 3:  # 'over the door'
            pl.q[:, 0] = start[0] + np.radians([0.0, -30.0, 20.0])
        return pl, ""

    monkeypatch.setattr(dc, "pose_plan_problem", plan)
    q = KINOVA_HOME
    door = {**MICROWAVE_DOOR, "door_open_deg": 50.0}
    ee = np.concatenate(sim.tool_pose(scene, rb, q))
    _, plans, why = microwave_open._plan_push_open(None, door, ee, q)
    assert why is None and len(plans) == 8 and len(asked) == 6  # 'back over the door' asked afresh


class _Check(open_door.AfterSwing):
    """What follows the swing as a fake: answers `ok`, and says when it was asked."""

    def __init__(self, ok, ran, asked=None):
        self.ok, self.ran, self.asked = ok, ran, asked

    def check(self, scene, rb, geom, cand, explain):
        self.ran.append("check")
        if self.asked is not None:
            self.asked.set()
        return self.ok, "the push-open plans" if self.ok else "no push-open"


class _AtRest:
    """The arm at the line-up's planned end; the straight-in and the way back out go in `ran`."""

    def __init__(self, ran=None, check_done=None):
        self.ran, self.check_done = ran, check_done

    def raw_joints(self):
        return np.zeros(7)

    def execute_joint_trajectory(self, names, points, **kw):
        # still running when the check answers: it ran meanwhile, not after
        self.ran.append(("in", self.check_done.is_set(), len(points)))
        return SimpleNamespace(error_code=0, error_string="")

    def move_joints(self, knots, cart_lengths=None):
        self.ran.append(("out", [float(q[0]) for q in knots]))
        return True


def _line_up(monkeypatch, ok, moved=True, kept=True, again=None, straight_in=False):
    """What _line_up_while_checking runs and returns for a check answering `ok`. The move to the
    line-up answers `moved`, and ends only once the check has been asked (within 5 s): a move run
    BEFORE the check fails here. `kept`: the plan has its checked plan to the line-up. `again`:
    plan_again's (plan, why). `straight_in`: APPROACH_EXACT, the straight-in from it clear."""
    ran, asked = [], threading.Event()
    leg = Plan(True, "ok", q=np.zeros((2, 7)))
    monkeypatch.setattr(open_door, "say", lambda *a, **k: None)
    monkeypatch.setattr(open_door, "APPROACH_EXACT", straight_in)
    monkeypatch.setattr(open_door, "trajectory_keep_out", lambda *a: None)
    monkeypatch.setattr(
        dc, "run_checked_plan", lambda *a: ran.append("move") or (asked.wait(5.0) and moved)
    )
    monkeypatch.setattr(
        dc,
        "checked_curobo_move",
        lambda ai, q, label, **kw: ran.append(("then", float(q[0]))) or True,
    )

    def plan_again():
        ran.append("again")
        return np.ones(7), again

    plan = {
        "q_pre": np.full(7, 0.1),
        "to_line_up": leg if kept else None,
        "leg": [np.full(7, 0.2), np.full(7, 0.3), np.full(7, 0.4)],
        "pre_p": np.zeros(3),
        "grasp": SimpleNamespace(position=np.array([0.1, 0.0, 0.0])),
    }
    check = _Check(ok, ran, asked)
    done = threading.Event()
    real_check = check.check

    def check_then_done(*a):
        try:
            return real_check(*a)
        finally:
            time.sleep(0.2)  # the straight-in, if it runs, starts before the check answers
            done.set()

    check.check = check_then_done
    out = open_door._line_up_while_checking(
        _AtRest(ran, done), None, None, {}, np.zeros(7), plan, check, plan_again
    )
    return ran, plan, out


def test_what_follows_the_swing_is_checked_while_the_arm_goes_to_the_line_up(monkeypatch):
    ran, plan, (q0, chosen, went_in) = _line_up(monkeypatch, True)
    assert sorted(ran) == ["check", "move"]  # one move, nothing planned again
    assert chosen is plan and plan["after"] == "the push-open plans" and not went_in
    np.testing.assert_allclose(q0, np.zeros(7))


def test_the_hand_goes_in_to_the_handle_while_the_check_finishes(monkeypatch):
    ran, plan, (_, chosen, went_in) = _line_up(monkeypatch, True, straight_in=True)
    assert sorted(ran[:2]) == ["check", "move"]
    assert ran[2] == ("in", False, ran[2][2])  # sent before the check answered
    assert ran[2][2] > 2  # timed as move_joints times it, not the bare knots
    assert chosen is plan and went_in


def test_a_failed_check_backs_the_hand_out_then_plans_again(monkeypatch):
    other = {"q_pre": np.full(7, 0.3)}
    ran, _, (_, chosen, went_in) = _line_up(monkeypatch, False, again=(other, ""), straight_in=True)
    out = [r for r in ran if r[0] == "out"]
    assert out == [("out", [0.3, 0.2, 0.1])]  # back along the straight-in to the line-up
    assert ran.index(out[0]) < ran.index("again")
    assert chosen is other and not went_in


def test_a_failed_check_plans_again_from_the_line_up_and_goes_to_the_new_one(monkeypatch):
    other = {"q_pre": np.full(7, 0.3)}
    ran, _, (q0, chosen, went_in) = _line_up(monkeypatch, False, again=(other, ""))
    assert ran[-2:] == ["again", ("then", 0.3)]
    assert chosen is other and not went_in
    np.testing.assert_allclose(q0, np.ones(7))  # the joints the new plan starts from


def test_a_failed_check_with_no_other_plan_stops_at_the_line_up(monkeypatch):
    with pytest.raises(
        dc.Refused,
        match="no handle in reach -- stopping at the line-up, before touching the handle",
    ):
        _line_up(monkeypatch, False, again=(None, "no handle in reach"))


def test_a_line_up_not_reached_is_refused_whatever_the_check_said(monkeypatch):
    with pytest.raises(dc.Refused, match="Did not reach the line-up point"):
        _line_up(monkeypatch, True, moved=False)


def test_without_a_plan_to_the_line_up_the_check_comes_first(monkeypatch):
    ran, plan, (_, chosen, _) = _line_up(monkeypatch, True, kept=False)
    assert ran == ["check", ("then", 0.1)]  # checked_curobo_move asks again, and refuses or runs it
    assert chosen is plan
    with pytest.raises(dc.Refused, match="stopping where it started"):
        _line_up(
            monkeypatch,
            False,
            kept=False,
            again=(None, "no handle in reach"),
        )


@pytest.mark.parametrize("defer", [False, True])
def test_a_deferred_check_asks_only_curobos_part_of_a_candidate(monkeypatch, defer):
    ran, cand = [], {}
    monkeypatch.setattr(open_door._CuroboFirst, "_refused", lambda self, cand: "")
    ok, _ = open_door._CuroboFirst(None, _Check(False, ran), defer=defer).check(
        None, None, {}, cand, False
    )
    assert (ok, ran) == ((True, []) if defer else (False, ["check"]))
    assert cand["curobo_ok"]


def test_only_the_microwaves_push_open_is_checked_on_the_way():
    assert microwave_open.PushOpen.ON_THE_WAY and not open_door.AfterSwing.ON_THE_WAY


def test_the_push_open_backs_off_as_soon_as_the_fingers_are_clear(door_sim, monkeypatch):
    ran = []
    monkeypatch.setattr(microwave_open, "say", lambda *a, **k: None)
    monkeypatch.setattr(microwave_open.time, "sleep", lambda s: ran.append(("sleep", s)))
    monkeypatch.setattr(
        microwave_open, "_run_push_exact", lambda ai, P, label, *a: ran.append(label)
    )
    monkeypatch.setattr(microwave_open, "_run_push_blended", lambda *a, **kw: None)
    monkeypatch.setattr(microwave_open, "_blend_ahead", lambda *a, **kw: lambda: None)
    monkeypatch.setattr(microwave_open, "save_door_geometry", lambda **kw: None)
    monkeypatch.setattr(microwave_open, "_pushed_open_deg", lambda P: 90.0)
    monkeypatch.setattr(dc, "gripper_on_the_move", lambda *a, **kw: lambda: None)

    class Arm:
        def gripper(self, position, **kw):
            ran.append(("gripper", position, kw))
            return True

    legs = [(label, None) for label in ("back off the handle", "push open")]
    microwave_open._run_push_plans(Arm(), None, legs, None, lambda: ran.append("released"))
    assert ran[:3] == [
        ("gripper", 0.0, {"open_threshold": microwave_open.PUSH_RELEASE_CLEAR}),
        "released",
        "back off the handle",
    ]
