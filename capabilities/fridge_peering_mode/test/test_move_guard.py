"""move_guard and the approach's moves after the chair run of 12-08 (run a5edf33: an aim planned by
cuRobo's own IK from a folded arm came "really close to Chris's space"): every move body-checked
(10 cm from the person's boxes) and logged, cuRobo's free IK never sent. No sim: the body check's
distances are stand-ins (test_body_layers runs the real one in the arm image)."""

import math
import types
from contextlib import contextmanager

import numpy as np
import pytest
import test_lookat  # noqa: F401 -- stubs rammp_arm and capability_engine when not installed
from fridge_peering_mode import base_follow as bf
from fridge_peering_mode import body_layers, poses
from fridge_peering_mode import level as lvl
from fridge_peering_mode import move_guard as mg
from fridge_peering_mode import shelf_grab as sg
from fridge_peering_mode.items import Item
from test_approach import front

HOME = np.array([0.47, -2.0, 3.12, -2.18, 0.06, -1.18, 1.28])


class Log:
    def __init__(self):
        self.lines = []

    def info(self, m):
        self.lines.append(("info", m))

    def warning(self, m):
        self.lines.append(("warning", m))

    error = warning


def person_from_j2(q):
    """A stand-in for the arm's distance to the person: 30 cm at J2 = 0, closing 1 cm per 0.01 rad
    of J2 (the arm folding back toward the lap)."""
    return 0.30 - float(np.max(np.asarray(q)[:, 1]))


@pytest.fixture
def fake_body(monkeypatch):
    """body_layers.clear_of_body on stand-in distances: the person by person_from_j2, the seat
    50 cm off."""

    def clear_of_body(joint_path, sim, margin_m, boxes=None):
        d = person_from_j2(joint_path) if boxes == "PERSON" else 0.5
        return d >= margin_m, d, "half_arm_1_link", f"{boxes.lower()}/lap"

    monkeypatch.setattr(body_layers, "clear_of_body", clear_of_body)

    def measure(q):
        return body_layers.check_path(q, None, boxes=("SEAT", "PERSON"))

    return measure


def path(j2_peak, n=5):
    q = np.zeros((n, 7))
    q[:, 1] = j2_peak * np.sin(np.linspace(0.0, math.pi, n))  # out and back: the middle nearest
    return q


# ------------------------------------------------------------------ the body check


def test_a_path_within_10_cm_of_the_person_is_refused(fake_body):
    log = Log()
    guard = mg.MoveGuard(log, fake_body)
    got = guard.check(path(0.15), "the aim", "aim")  # 15 cm at its closest: sent
    assert got.ok and got.person_m == pytest.approx(0.15)
    with pytest.raises(mg.MoveRefused, match="needs 10 cm"):
        guard.check(path(0.25), "the aim", "aim")  # 5 cm in the middle of the path
    # the whole path, densified (2 deg steps at most), not only its waypoints
    got = guard.check(np.array([[0, 0.0, 0, 0, 0, 0, 0], [0, 0.15, 0, 0, 0, 0, 0]]), "a", "plan")
    assert got.ok and got.points == 1 + math.ceil(0.15 / body_layers.DENSE_STEP_RAD)
    refused = [m for k, m in log.lines if k == "warning"]
    assert len(refused) == 1 and "REFUSED, nothing sent" in refused[0]
    assert "person 5.0 cm" in refused[0] and "start [" in refused[0] and "end [" in refused[0]
    # every move logged with its kind, start and end joints and its least distance to the person
    assert [m[0] for m in guard.moves] == ["aim", "aim", "plan"]
    assert all(f"move [{k}]" in m for (k, *_), (_, m) in zip(guard.moves, log.lines, strict=True))


def test_the_person_rule_reads_the_unpadded_person_and_the_padded_seat():
    seat, person = body_layers.seat_and_person()
    padded_person = body_layers.load_boxes(layers=("person",))
    assert len(person) == len(padded_person) > 0 and len(seat) > 0
    grown = [np.all(np.asarray(p.half) > np.asarray(u.half)) for p, u in
             zip(padded_person, person, strict=True)]  # fmt: skip
    assert any(grown)  # the person's boxes are measured as written, not padded
    assert body_layers.PERSON_CLEAR_M == pytest.approx(0.10)


# ------------------------------------------------------------------ the guarded arm


class FakeArm:
    def __init__(self):
        self.q = np.zeros(7)
        self.sent, self.planned, self.streams = [], [], 0

    def raw_joints(self):
        return self.q.copy()

    def plan_to_joints(self, q_goal, start, *a, **k):
        self.planned.append(np.asarray(q_goal, dtype=float))
        t = np.linspace(0.0, 2.0, 5)
        q = np.linspace(np.asarray(start, float), np.asarray(q_goal, float), 5)
        return types.SimpleNamespace(success=True, message="", t=t, q=q, qd=np.zeros_like(q))

    def plan_to_pose(self, pos, quat, start):
        t = np.linspace(0.0, 2.0, 5)
        q = np.linspace(np.asarray(start, float), np.full(7, 0.05), 5)
        return types.SimpleNamespace(success=True, message="", t=t, q=q, qd=np.zeros_like(q))

    def execute_joint_trajectory(self, names, points, **kw):
        self.sent.append([p[1] for p in points])
        self.q = np.asarray(points[-1][1], dtype=float)
        return types.SimpleNamespace(error_code=0, error_string="")

    def go_to_preset(self, *a, **k):
        raise AssertionError("never reached: the guard refuses it")

    go_to_ee_pose = go_to_ee_poses = go_to_preset

    @contextmanager
    def stream(self, controller, *a, **k):
        self.streams += 1
        yield types.SimpleNamespace(send=lambda *a: None)


def guarded(fake_body):
    raw, log = FakeArm(), Log()
    return raw, mg.GuardedArm(raw, mg.MoveGuard(log, fake_body), speed_scale=0.5), log


def test_moves_the_driver_plans_unseen_and_free_ik_are_refused(fake_body):
    raw, arm, log = guarded(fake_body)
    assert arm.go_to_ee_pose((0.5, 0, 0.3), (0, 0, 0, 1), "approach: view -> pre-grasp") is False
    assert arm.go_to_preset("home") is False and arm.go_to_ee_poses([]) is False
    assert "refused" in arm.last_error
    # a plan_to_pose plan (cuRobo's own IK) may be made, never sent
    plan = arm.plan_to_pose((0.5, 0, 0.3), (0, 0, 0, 1), raw.q)
    res = arm.execute_joint_trajectory(
        [], [(t, q, qd) for t, q, qd in zip(plan.t, plan.q, plan.qd, strict=True)]
    )
    assert res.error_code == mg.REFUSED_CODE and "free-IK" in res.error_string
    assert raw.sent == []


def test_go_to_joint_config_sends_the_checked_plan(fake_body):
    raw, arm, log = guarded(fake_body)
    goal = np.array([0.1, 0.12, 0, 0, 0, 0, 0])
    previewed = arm.plan_to_joints(goal, raw.q)  # shelf_grab.pick_pre's preview
    assert arm.go_to_joint_config(goal, "approach: view -> pre-grasp") is True
    assert len(raw.planned) == 1  # the previewed plan, not a new one
    assert np.allclose(raw.sent[0], previewed.q)
    assert arm._label == ("trajectory", "")
    # too near the person: refused, nothing sent
    assert arm.go_to_joint_config(np.array([0.1, 0.25, 0, 0, 0, 0, 0]), "too near") is False
    assert len(raw.sent) == 1 and "needs 10 cm" in arm.last_error


def test_a_stream_opens_only_on_a_checked_prediction(fake_body):
    raw, arm, log = guarded(fake_body)
    with pytest.raises(mg.MoveRefused):
        with arm.stream("ee_twist"):
            pass
    assert raw.streams == 0
    arm.check_path(path(0.1), "grab: the push (predicted joints)")
    with arm.labelled("stream", "grab: the push"):
        with arm.stream("ee_twist"):
            pass
    assert raw.streams == 1
    with pytest.raises(mg.MoveRefused):  # one permit per check
        with arm.stream("ee_twist"):
            pass
    with pytest.raises(mg.MoveRefused):  # a prediction too near: no permit
        arm.check_path(path(0.25), "grab: the raise (predicted joints)")
    assert arm.guard.permits == 0


def test_the_grabs_push_and_raise_are_checked_before_anything_moves(fake_body):
    raw, arm, log = guarded(fake_body)

    def plan(j2):
        q = path(j2).tolist()
        return [[0.0] * len(q), q, [[0.0] * 7] * len(q)]

    solved = ["too far", (HOME, 0.3, {"push": plan(0.1), "raise": plan(0.1)})]
    sg.body_check_streams(arm, solved)
    assert arm.guard.permits == 2
    solved = [(HOME, 0.3, {"push": plan(0.1), "raise": plan(0.25)})]
    with pytest.raises(sg.GrabRefused, match="raise"):
        sg.body_check_streams(arm, solved)
    with pytest.raises(sg.GrabRefused, match="no predicted joints"):
        sg.body_check_streams(arm, [(HOME, 0.3, {"push": plan(0.1)})])
    sg.body_check_streams(raw, solved)  # no guard (shelf view's own grab): nothing checked


def test_pick_pre_passes_over_a_plan_too_near_the_person(fake_body):
    raw, arm, log = guarded(fake_body)
    near = np.array([0, 0.25, 0, 0, 0, 0, 0])  # its plan comes 5 cm from the person
    far = np.array([0, 0.05, 0, 0, 0, 0, 0])
    w = {"push": None}
    found = [[(near, 0.2, w, (0.05, "")), (far, 0.3, w, (0.05, ""))]]
    out = sg.pick_pre(arm, found, [None], raw.q, lambda m: None)
    assert np.allclose(out[0][0], far)
    found = [[(near, 0.2, w, (0.05, ""))]]
    with pytest.raises(sg.GrabRefused, match="the body check"):
        sg.pick_pre(arm, found, [None], raw.q, lambda m: None)


# ------------------------------------------------------------------ never cuRobo's free IK


class NoGoal:
    def goal(self, T_S_cam, q_seed):
        return None, "J4 at -142 deg, near its limit"


def test_the_approach_look_at_never_falls_back_to_curobos_ik():
    arm = FakeArm()
    arm.plan_to_pose = lambda *a, **k: pytest.fail("cuRobo's own IK in the approach")
    log = Log()
    got = lvl.plan_lookat(arm, NoGoal(), np.eye(4), np.eye(4), arm.q, (), 0.5, log, free_ik=False)
    assert not got.success and "no cuRobo free IK" in got.message
    got = lvl.plan_lookat(arm, None, np.eye(4), np.eye(4), arm.q, (), 0.5, log, free_ik=False)
    assert not got.success


def aim_session(goal):
    """An ApproachViews whose camera looks 5 deg off the can (the aim's case), on fakes."""
    from scipy.spatial.transform import Rotation

    fr = front(origin=(0.97, 0.0, 0.27))
    p_cam = np.array([0.55, 0.0, 0.40])
    R_cam = poses.look_at(p_cam, p_cam + [1.0, 0.0, 0.0], np.array([0.0, 0.0, 1.0]))
    centre = p_cam + 0.45 * np.array([1.0, math.tan(math.radians(5.0)), 0.0])
    arm = FakeArm()
    arm.ee_state = lambda: types.SimpleNamespace(
        position=p_cam, orientation=Rotation.from_matrix(R_cam).as_quat()
    )
    executed = []
    v = types.SimpleNamespace(
        _arm=arm, _T_cam_G=np.eye(4), _front=fr, _level=goal,
        _execute=lambda plan, label, speed_scale=None: executed.append((plan, label)),
    )  # fmt: skip
    a = object.__new__(bf.ApproachViews)
    a._v, a._log = v, Log()
    a._settle = lambda: None
    item = Item("can_1", "can", 0.9, tuple(centre), (0.066, 0.066, 0.12), 0.1, 0.0, 0.0, -0.06,
                (0, 0, 1, 1), 0)  # fmt: skip
    return a, item, executed


def test_the_aim_without_a_local_goal_does_not_move():
    a, item, executed = aim_session(NoGoal())
    assert a._aim(item) is None and executed == []
    assert any("no local IK goal" in m for _, m in a._log.lines)


class SmallTurn:
    def goal(self, T_S_cam, q_seed):
        return np.asarray(q_seed) + np.radians([4, 0, 0, 0, 0, 0, 2]), ""


class BigTurn:
    def goal(self, T_S_cam, q_seed):
        return np.asarray(q_seed) + np.radians([40, 0, 0, 0, 0, 0, 0]), ""


def test_the_aim_is_one_small_local_ik_joint_move_or_none():
    a, item, executed = aim_session(SmallTurn())
    plan = a._aim(item)
    assert plan is not None and len(executed) == 1 and executed[0][1] == "approach: the aim"
    assert np.allclose(plan.q[-1], np.radians([4, 0, 0, 0, 0, 0, 2]))
    a, item, executed = aim_session(BigTurn())  # a joint turned 40 deg: no aim
    assert a._aim(item) is None and executed == []


# ------------------------------------------------------------------ the user's forearm (twin 12-08)


def test_the_forearm_box_parameter():
    (box,) = body_layers.forearm_boxes([-0.327, -0.0175, 0.388, 0.37, 0.09, 0.08])
    assert box.centre == (-0.327, -0.0175, 0.388)
    assert box.half == pytest.approx((0.185, 0.045, 0.04))
    for bad in ([], [0.0] * 5, [0.0, 0.0, 0.0, 0.1, 0.0, 0.1]):
        with pytest.raises(ValueError):
            body_layers.forearm_boxes(bad)


def test_the_forearm_rule_never_closes_in_on_it():
    # 10 cm; a move starting or ending nearer (the look-at is 5.2 cm off): its nearer end less 5 mm
    assert body_layers.forearm_need(0.20, 0.15) == pytest.approx(0.10)
    assert body_layers.forearm_need(0.052, 0.30) == pytest.approx(0.047)
    assert body_layers.forearm_need(0.30, 0.052) == pytest.approx(0.047)


@pytest.fixture
def fake_forearm(monkeypatch):
    """clear_of_body on stand-ins: the forearm by J2 (5.2 cm at J2 = 0, closing 1 cm per 0.01 rad
    of J2 down), the person and the seat far."""

    def clear_of_body(joint_path, sim, margin_m, boxes=None):
        q = np.atleast_2d(np.asarray(joint_path))
        if boxes and str(boxes[0].name).startswith("forearm/"):
            d = 0.052 + float(np.min(q[:, 1]))
            return d >= margin_m, d, "half_arm_2_link", "forearm/0"
        return True, 0.5, "half_arm_1_link", "person/lap"

    monkeypatch.setattr(body_layers, "clear_of_body", clear_of_body)
    return body_layers.forearm_boxes([-0.327, -0.0175, 0.388, 0.37, 0.09, 0.08])


def test_a_move_over_the_forearm_is_refused_and_logged(fake_forearm):
    log = Log()
    guard = mg.MoveGuard(log, forearm=fake_forearm)
    guard._sim = object()  # the stand-in needs none
    out = np.zeros((5, 7))
    out[:, 1] = [0.0, 0.05, 0.10, 0.10, 0.10]  # away from it: passes
    got = guard.check(out, "approach: the line to the intermediate", "stream")
    assert got.ok and got.forearm_need == pytest.approx(0.047)
    over = out.copy()
    over[:, 1] = [0.0, -0.01, -0.03, 0.05, 0.10]  # 2.2 cm over it on the way: the twin's line
    with pytest.raises(mg.MoveRefused, match="forearm"):
        guard.check(over, "approach: the line to the intermediate", "stream")
    with pytest.raises(mg.MoveRefused, match="forearm"):  # and its reverse, the back-out
        guard.check(over[::-1], "approach: the line, reversed", "back-out")
    lines = [m for _, m in log.lines]
    assert all("forearm " in m and "needs 4.7" in m for m in lines)


def test_joint_paths_end_where_asked_and_move_first_joints_first():
    q0 = np.radians([29.9, -112.1, 202.4, -125.0, -20.0, -75.5, 110.7])
    q1 = np.radians([8.5, -45.0, 172.8, -128.1, -26.1, 3.8, 108.2])
    paths = dict(bf.joint_paths(q0, q1))
    assert list(paths)[:2] == ["a joint line", "J2, J6 first, then the rest"]
    for p in paths.values():
        assert np.allclose(p.q[0], q0) and np.allclose(p.q[-1], q1)
        assert np.all(np.diff(p.t) > 0) and np.allclose(p.qd[[0, -1]], 0.0)
        step = np.max(np.abs(np.diff(p.q, axis=0)), axis=0) / np.diff(p.t).min()
        assert np.all(np.abs(p.qd) <= bf.JOINT_PATH_SPEED_RAD_S * 1.9 + 1e-9)  # min-jerk peak
        assert step.shape == (7,)
    p = paths["J2, J6 first, then the rest"]
    k = int(np.flatnonzero(np.isclose(p.q[:, 1], q1[1]) & np.isclose(p.q[:, 5], q1[5]))[0])
    assert np.allclose(p.q[k, [0, 2, 3, 4, 6]], q0[[0, 2, 3, 4, 6]])
