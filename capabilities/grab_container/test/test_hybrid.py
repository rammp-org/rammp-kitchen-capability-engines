"""grasp.grab's hybrid route: cuRobo to the pre-grasp (a joint goal), a streamed straight push, a streamed raise
straight up; the pre-grasp of the detected brim point, or of another round the brim (brim_points, pre_grasp_options)
when cuRobo refuses it."""

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from capability_engine.arm import Plan
from scipy.spatial.transform import Rotation
from test_ring import CENTRE, VIEW_POS, FakeArm, FakeCamera, FakeModel, frames

from grab_container import grasp, route_check

URDF = (Path(__file__).parent / "gen_1_5_arm.urdf").read_text()


def q_of(i):
    return [0.1 * (i + 1), -1.2, 0.3, -2.4, 0.5, 0.6, 0.7]


class HybridArm(FakeArm):
    """cuRobo refuses the pre-grasps in `refuse` (by position in the order asked); the driver fails the move once
    started on `moves_then_fails`. `moves`: each executed trajectory (label, last joints, kwargs); `planned`: each ask
    (goal joints, deadline)."""

    def __init__(self, refuse=(), moves_then_fails=None):
        super().__init__()
        self.refuse, self.moves_then_fails, self.q, self.planned = set(refuse), moves_then_fails, [0.0] * 7, []

    def robot_description(self):
        return "<robot/>"

    def raw_joints(self):
        return list(self.q)

    def plan_to_joints(self, q, start, deadline=None):
        n = len(self.planned)
        self.planned.append((list(q), deadline))
        if n in self.refuse:
            return Plan(False, "MotionGenStatus.IK_FAIL: no collision-free joint solution AT the goal")
        t = np.array([0.0, 1.0])
        qs = np.array([start, q], dtype=float)
        return Plan(True, "", t, qs, np.zeros_like(qs))

    def gripper_state(self):
        return SimpleNamespace(position=0.0)

    def execute_joint_trajectory(self, names, points, *, gripper=None, **kw):
        points = list(points)
        self.narrowed = gripper  # what the fingers do as the arm moves
        self.grips += [] if gripper is None else [gripper.position]
        self.moves.append(("approach: view -> pre-grasp", [float(x) for x in points[-1][1]], kw))
        if len(self.planned) - 1 == self.moves_then_fails:
            self.q = [0.2] * 7
            return SimpleNamespace(error_code=-11, error_string="halted: unexpected contact")
        self.q = [float(x) for x in points[-1][1]]
        return SimpleNamespace(error_code=0, error_string="")


def run(
    monkeypatch,
    arm,
    stream_stop=None,
    reachable=lambda i: True,
    standoff=grasp.HYBRID_STANDOFF_M,
    low=lambda i: None,
    pick_up_low=lambda i: None,
    progress=lambda *a, **k: None,
    **motion,
):
    """grab, hybrid, executing, with pre_grasp_options faked: every brim point it is given has a pre-grasp (q_of(its
    index)) unless `reachable(index)` says not, and whose plan (grasp._way_low) or pick-up (grasp._pick_up_low) is
    under the floor when `low(index)` or `pick_up_low(index)` gives a reason. (out, pushed, given points, options)."""
    cam, pushed, seen = FakeCamera(frames([CENTRE] * grasp.N_FRAMES)), [], {"points": [], "options": [], "calls": 0}
    run.calls = 0

    def stream_move(arm_, path, quat, speed, label, log, rot=None, **kw):
        pushed.append((label, path, quat, speed, kw, grasp.stream.STOP_FORCE_N))
        if stream_stop:
            raise grasp.stream.Abort(stream_stop)
        return {}

    def pre_grasp_options(model, points, q_now, **kw):
        base = len(seen["points"])  # the detected point is asked alone first, the others (if needed) after
        seen["points"] += list(points)
        seen["calls"] += 1
        run.calls = seen["calls"]
        options = []
        for i, (around, yaw, edge) in enumerate(points, start=base):
            if reachable(i):
                _, p_grasp, _, R = grasp.grasp_targets(edge, yaw)
                options.append(
                    dict(around=around, yaw=yaw, p_grasp=p_grasp, R=R, standoff=standoff, q_pre=q_of(i), change=0.5)
                )
        seen["options"] += options
        return options

    def index(option):
        return int(round(option["q_pre"][0] / 0.1)) - 1

    def pick_up(option):
        option["floor"] = dict(z=0.2, container=[0.8, 0.0, 0.2])
        return pick_up_low(index(option))

    monkeypatch.setattr(grasp.stream, "stream_move", stream_move)
    monkeypatch.setattr(grasp, "pre_grasp_options", pre_grasp_options)
    monkeypatch.setattr(grasp, "_add_pick_ups", lambda model, options: options)
    monkeypatch.setattr(grasp, "_pick_up_low", pick_up)
    monkeypatch.setattr(grasp, "_way_low", lambda option, plan, gripper: low(index(option)))
    monkeypatch.setattr(route_check, "ToolModel", lambda description: object())
    out = grasp.grab(arm, cam, FakeModel(cam), True, lambda s: None, progress, VIEW_POS, "hybrid", **motion)
    return out, pushed, seen["points"], seen["options"]


def test_hybrid_goes_to_the_detected_points_pre_grasp_pushes_straight_in_and_lifts_straight_up(monkeypatch):
    arm = HybridArm()
    motion = {"control_mode": 1, "gains": "medium"}
    stop = grasp.stream.STOP_FORCE_N
    out, pushed, points, options = run(monkeypatch, arm, **motion)
    assert out["raised"] and out["route"] == "hybrid" and out["around_deg"] == 0.0
    assert arm.grips == [grasp.GRIP_OPEN, grasp.GRIP_CLOSE]
    ((a_label, a_q, a_kw),) = arm.moves  # the one planned move: view -> pre-grasp, exactly cuRobo's plan to the joints
    assert (a_label, a_q) == ("approach: view -> pre-grasp", q_of(0))
    assert a_kw == {**motion, "speed_scale": grasp.rammp_arm.GO_TO_SPEED_SCALE}
    ((goal, deadline),) = arm.planned
    assert goal == q_of(0) and deadline is None  # no time limit of the search's own
    (p_label, push, p_quat, p_speed, p_kw, p_stop), (r_label, lift, r_quat, r_speed, r_kw, r_stop) = pushed
    assert (p_label, r_label, p_kw, r_kw) == ("push", "raise", {}, {})  # both ee_twist
    assert p_speed == pytest.approx(grasp.STREAM_SPEED_SCALE * grasp.STREAM_APPROACH_SPEED_MPS)
    assert r_speed == pytest.approx(grasp.STREAM_SPEED_SCALE * grasp.HYBRID_RAISE_SPEED_MPS)
    approach = np.asarray(out["approach"])
    assert np.allclose(push.p1, out["grasp_point"])
    assert np.allclose((push.p1 - push.p0) / grasp.HYBRID_STANDOFF_M, approach)  # 8 cm straight in along the approach
    assert np.allclose(lift.p0, out["grasp_point"]) and np.allclose(lift.p1 - lift.p0, [0, 0, grasp.HYBRID_RAISE_M])
    assert np.allclose(r_quat, p_quat)  # lifted as gripped: no leveling turn
    assert (p_stop, r_stop) == (stop, grasp.HYBRID_RAISE_STOP_FORCE_N) and grasp.stream.STOP_FORCE_N == stop
    # the usual case: the detected brim point planned at once (the others' IK only solved alongside, never asked)
    assert [g for g, _ in arm.planned] == [q_of(0)] and points[0][0] == 0.0


def test_brim_points_round_the_circle_the_detected_first_then_nearest_the_hand():
    ring = {"centre": [0.9, 0.05], "radius": grasp.RING_RADIUS_M, "height": 0.25}
    edge = np.array([0.82, 0.07, 0.25])
    hand = np.array([0.7, -0.2, 0.45])
    points = grasp.brim_points(ring, -14.0, edge, hand)
    assert len(points) == 2 * int(grasp.AROUND_MAX_DEG / grasp.AROUND_STEP_DEG) + 1
    assert points[0][0] == 0.0 and np.allclose(points[0][2], edge)
    d = [np.linalg.norm(e - hand) for _, _, e in points[1:]]
    assert d == sorted(d)
    for around, yaw, e in points[1:]:  # on the circle, facing its approach
        assert np.isclose(np.linalg.norm(e[:2] - ring["centre"]), grasp.RING_RADIUS_M) and e[2] == 0.25
        assert np.isclose(yaw, -14.0 + around)


def test_hybrid_raise_stop_holds_and_restores_the_force_stop(monkeypatch):
    arm = HybridArm()
    stop = grasp.stream.STOP_FORCE_N
    out, pushed, _, _ = run(monkeypatch, arm, stream_stop=None)  # sets up the fakes; then the raise stops on a rerun
    calls = []

    def stream_move(arm_, path, quat, speed, label, log, rot=None, **kw):
        calls.append(label)
        if label == "raise":
            raise grasp.stream.Abort("raise: force 21.0 N off its start -- stopped, HOLDING HERE")
        return {}

    monkeypatch.setattr(grasp.stream, "stream_move", stream_move)
    arm = HybridArm()
    cam = FakeCamera(frames([CENTRE] * grasp.N_FRAMES))
    out = grasp.grab(arm, cam, FakeModel(cam), True, lambda s: None, lambda *a, **k: None, VIEW_POS, "hybrid")
    assert calls == ["push", "raise"] and out["raised"] is False and grasp.stream.STOP_FORCE_N == stop
    assert arm.grips == [grasp.GRIP_OPEN, grasp.GRIP_CLOSE]  # holds the grip where it stopped


def test_a_refused_pre_grasp_goes_on_to_the_next_brim_point(monkeypatch):
    arm = HybridArm(refuse={0, 1})
    out, pushed, points, options = run(monkeypatch, arm)
    assert run.calls == 2  # the detected point, and the others in one batch (alongside cuRobo)
    assert [g for g, _ in arm.planned] == [q_of(0), q_of(1), q_of(2)]  # asked in order, the third planned
    assert [m[1] for m in arm.moves] == [q_of(2)]  # only it ran
    assert out["around_deg"] == points[2][0] and np.allclose(out["grasp_point"], options[2]["p_grasp"])
    push = pushed[0][1]
    assert np.allclose(push.p1, options[2]["p_grasp"])  # pushed in at the point that planned, along its approach
    assert np.allclose((push.p1 - push.p0) / grasp.HYBRID_STANDOFF_M, options[2]["R"][:, 2])


def test_a_way_to_the_brim_under_the_floor_goes_on_to_the_next_brim_point(monkeypatch):
    """cuRobo's world has no table: a plan that dips under the floor is never run, the next brim point is asked."""
    arm = HybridArm()
    out, _, points, _ = run(monkeypatch, arm, low=lambda i: "down to 12 cm (the table)" if i < 2 else None)
    assert [g for g, _ in arm.planned] == [q_of(0), q_of(1), q_of(2)] and [m[1] for m in arm.moves] == [q_of(2)]
    assert out["around_deg"] == points[2][0] and out["floor"]["z"] == 0.2


def test_every_way_under_the_floor_holds_at_the_view(monkeypatch):
    arm = HybridArm()
    with pytest.raises(grasp.Abort, match="no safe way to the brim.*HOLDING HERE"):
        run(monkeypatch, arm, low=lambda i: "down to 12 cm (the table)")
    assert arm.moves == []  # nothing ran


def test_the_fingers_narrow_as_the_arm_sets_off_not_before(monkeypatch):
    arm, order = HybridArm(), []
    real = arm.gripper
    arm.gripper = lambda position, *a, **kw: order.append(("gripper", position)) or real(position, *a, **kw)
    move = arm.execute_joint_trajectory
    arm.execute_joint_trajectory = lambda *a, **kw: order.append(("move", kw["gripper"].position)) or move(*a, **kw)
    run(monkeypatch, arm)
    assert order == [("move", grasp.GRIP_OPEN), ("gripper", grasp.GRIP_CLOSE)]
    assert (arm.narrowed.force, arm.narrowed.speed) == (grasp.GRIP_FORCE, grasp.GRIP_SPEED)


def test_the_start_of_the_way_is_checked_with_the_fingers_where_they_are(monkeypatch):
    """Wider open they hang lower, until they have narrowed (GRIP_MOVE_S)."""
    checked = []

    class Floor:
        def __init__(self, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def check(self, qs, gripper, what):
            checked.append((len(qs), gripper))

    monkeypatch.setattr(grasp.floor, "Floor", Floor)
    monkeypatch.setattr(grasp.rammp_arm, "GO_TO_SPEED_SCALE", 0.5)  # the plan's 0.75 s are 1.5 s
    plan = SimpleNamespace(t=np.arange(0.0, 4.01, 0.5), q=np.zeros((9, 7)))
    assert grasp._way_low(dict(floor={}), plan, 0.0) is None
    assert checked == [(3, 0.0), (9, grasp.GRIP_OPEN)]  # t 0, 0.5, and the first point after 0.75


def test_the_push_length_is_the_chosen_pre_grasps(monkeypatch):
    out, pushed, _, _ = run(monkeypatch, HybridArm(), standoff=grasp.HYBRID_STANDOFFS_M[2])
    assert pushed[0][1].length == pytest.approx(grasp.HYBRID_STANDOFFS_M[2])


def test_points_with_no_pre_grasp_are_not_asked(monkeypatch):
    arm = HybridArm()
    out, _, points, _ = run(monkeypatch, arm, reachable=lambda i: i >= 4)
    assert [g for g, _ in arm.planned] == [q_of(4)] and out["around_deg"] == points[4][0]


def test_a_pre_grasp_move_that_fails_once_moving_holds_and_tries_no_other(monkeypatch):
    arm = HybridArm(moves_then_fails=0)
    with pytest.raises(grasp.Abort, match="unexpected contact -- HOLDING HERE"):
        run(monkeypatch, arm)
    assert len(arm.planned) == 1 and len(arm.moves) == 1 and arm.grips == [grasp.GRIP_OPEN]


def test_slow_refusals_do_not_end_the_search(monkeypatch):
    """No time limit: however long cuRobo takes to refuse them, the points after are still tried."""
    arm = HybridArm(refuse={0, 1, 2, 3, 4, 5, 6, 7})
    clock = {"t": 0.0}
    monkeypatch.setattr(grasp.time, "monotonic", lambda: clock["t"])
    real = arm.plan_to_joints

    def slow(q, start, deadline=None):
        clock["t"] += 5.0
        return real(q, start, deadline)

    arm.plan_to_joints = slow
    out, _, points, _ = run(monkeypatch, arm)
    assert len(arm.planned) == 9 and out["around_deg"] == points[8][0]


def test_a_long_search_keeps_saying_it_is_alive(monkeypatch):
    """The orchestrator ends an action that reports no progress for 120 s."""
    arm, said = HybridArm(), []
    real = arm.plan_to_joints

    def slow(*a, **k):
        time.sleep(0.2)
        return real(*a, **k)

    arm.plan_to_joints = slow
    monkeypatch.setattr(grasp, "SEARCH_BEAT_S", 0.02)
    out, *_ = run(monkeypatch, arm, progress=lambda *a, **k: said.append(a))
    assert out["raised"] and any("still planning" in str(a) for a in said)


def test_a_pick_up_under_the_floor_costs_no_curobo_plan(monkeypatch):
    arm = HybridArm()
    out, _, points, _ = run(monkeypatch, arm, pick_up_low=lambda i: "the lift ... (the table)" if i < 3 else None)
    assert [g for g, _ in arm.planned] == [q_of(3)] and out["around_deg"] == points[3][0]


def test_every_point_refused_holds_and_says_so(monkeypatch):
    arm = HybridArm(refuse=set(range(50)))
    with pytest.raises(grasp.Abort, match="no safe way to the brim"):
        run(monkeypatch, arm)
    assert len(arm.planned) == 13 and arm.moves == []  # every brim point asked, nothing ran
    assert arm.grips == []  # not even the fingers moved


def test_hybrid_refuses_at_the_view_when_no_brim_point_has_a_pre_grasp(monkeypatch):
    arm = HybridArm()
    with pytest.raises(grasp.Abort, match="can't reach the brim.*move it further out"):
        run(monkeypatch, arm, reachable=lambda i: False)
    assert arm.grips == [] and arm.moves == []  # nothing opened or moved


@pytest.mark.parametrize("free, left", [(None, 13), ([-20.0], 1), ([-20.0, 10.0, 25.0], 3), ([], 1)])
def test_only_the_tables_free_angles_are_tried_round_the_brim(monkeypatch, free, left):
    """approach_free_space: a brim point at a blocked angle is not an alternative. The approach here is at yaw -20."""
    seen = []
    monkeypatch.setattr(grasp, "_grab_hybrid", lambda *a, **k: seen.append(a[-1]))
    cam = FakeCamera(frames([CENTRE] * grasp.N_FRAMES))
    args = (HybridArm(), cam, FakeModel(cam), True, lambda s: None, lambda *a, **k: None, VIEW_POS, "hybrid")
    grasp.grab(*args, yaw_deg=-20.0, free_yaws=free)
    assert len(seen[0]) == left and seen[0][0][0] == 0.0


def test_hybrid_stop_on_the_push_holds_open(monkeypatch):
    arm = HybridArm()
    with pytest.raises(grasp.Abort, match="push: force 12.5 N"):
        run(monkeypatch, arm, stream_stop="push: force 12.5 N off its start -- stopped, HOLDING HERE")
    assert arm.grips == [grasp.GRIP_OPEN] and [m[0] for m in arm.moves] == ["approach: view -> pre-grasp"]


def test_pre_grasp_options_on_the_arms_model():
    """The batch on gen_1_5's model, at a real grab's brim (2026-12-09: grab point [0.741, 0.087, 0.236], approach yaw
    -14 deg, the arm near its pre-grasp): every option's pre-grasp joints put the tool on its pre-grasp, in the grabbing
    shape, within PRE_MAX_CHANGE_DEG of the arm; the push reaches the grasp; in the brim points' order."""
    model = route_check.ToolModel(URDF)
    q_now = np.radians([82, -66, 116, -133, -2, 31, -66])
    yaw = -14.2
    a = grasp.grasp_orientation(yaw)[:2, 2]
    a /= np.linalg.norm(a)
    edge = np.array([0.741, 0.087, 0.236]) - grasp.GRASP_OFFSET_BASE
    ring = {"centre": (edge[:2] + grasp.RING_RADIUS_M * a).tolist(), "radius": grasp.RING_RADIUS_M, "height": edge[2]}
    tool = model.fk(q_now)[0]
    points = grasp.brim_points(ring, yaw, edge, tool)
    options = grasp.pre_grasp_options(model, points, q_now)
    assert options and options[0]["around"] == 0.0  # the detected point has one (as on the robot)
    order = [pt[0] for pt in points]
    assert [order.index(o["around"]) for o in options] == sorted(order.index(o["around"]) for o in options)
    for o in options:
        q = np.asarray(o["q_pre"])
        pos, rot, _, _ = model.fk(q)
        pre = o["p_grasp"] - o["standoff"] * o["R"][:, 2]
        assert np.linalg.norm(pos - pre) <= grasp.IK_POSITION_TOL_M + 1e-6
        assert (rot * Rotation.from_matrix(o["R"]).inv()).magnitude() <= grasp.IK_ROTATION_TOL_RAD + 1e-6
        assert np.degrees(q[1]) <= grasp.PRE_J2_MAX_DEG + 1e-6
        assert np.degrees(np.max(np.abs(grasp._wrap(q - q_now)))) <= grasp.PRE_MAX_CHANGE_DEG + 1e-6
    assert len(options) >= 3  # alternatives exist round the brim


def test_hybrid_dry_run_plans_the_pre_grasp_only():
    class Plans(FakeArm):
        def raw_joints(self):
            return [0.0] * 7

        def plan_to_pose(self, pos, quat, start, hold=0):
            self.planned = np.asarray(pos)
            return Plan(True, "ok", np.array([0.0, 1.5]), np.array([start, start]))

    arm, cam = Plans(), FakeCamera(frames([CENTRE] * grasp.N_FRAMES))
    out = grasp.grab(arm, cam, FakeModel(cam), False, lambda s: None, lambda *a, **k: None, VIEW_POS, "hybrid")
    assert not out["executed"] and arm.moves == [] and arm.grips == []
    gp, a = np.asarray(out["grasp_point"]), np.asarray(out["approach"])
    assert np.allclose(arm.planned, gp - grasp.HYBRID_STANDOFF_M * a)


@pytest.mark.parametrize("scale", [0.5, 0.9, 1.0])
def test_a_stream_speed_scale_that_keeps_every_streamed_move_within_5_cm_s_is_taken(scale):
    grasp.check_stream_speed_scale(scale)


@pytest.mark.parametrize("scale", [0.0, -1.0, 1.01, 1.66, 3.0])
def test_a_stream_speed_scale_that_overspeeds_a_streamed_move_is_refused(scale):
    with pytest.raises(ValueError, match=r"must be in \(0, 1\.00\]: at 1\.00 the hybrid raise streams at 5\.00 cm/s"):
        grasp.check_stream_speed_scale(scale)
