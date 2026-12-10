"""move_guard and the approach's moves after the chair run of 12-08 (run a5edf33: an aim planned by
cuRobo's own IK from a folded arm came "really close to Chris's space"): every move body-checked
(10 cm from the person's boxes) and logged, cuRobo's IK only a goal whose path is checked. No sim:
the body check's distances are stand-ins (test_body_layers runs the real one in the arm image)."""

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
        self.sent, self.planned, self.streams, self.speeds = [], [], 0, []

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
        self.speeds.append(kw.get("speed_scale"))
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


def test_moves_the_driver_plans_unseen_are_refused_and_curobos_ik_runs_only_checked(fake_body):
    raw, arm, log = guarded(fake_body)
    assert arm.go_to_ee_pose((0.5, 0, 0.3), (0, 0, 0, 1), "approach: view -> pre-grasp") is False
    assert arm.go_to_preset("home") is False and arm.go_to_ee_poses([]) is False
    assert "refused" in arm.last_error
    # a plan_to_pose plan (its goal from cuRobo's IK): checked whole, as sent, and marked so
    plan = arm.plan_to_pose((0.5, 0, 0.3), (0, 0, 0, 1), raw.q)
    with arm.labelled("plan", "look-at"):
        res = arm.execute_joint_trajectory(
            [], [(t, q, qd) for t, q, qd in zip(plan.t, plan.q, plan.qd, strict=True)]
        )
    assert res.error_code == 0 and len(raw.sent) == 1
    assert any(f"move [plan] look-at {mg.CUROBO_IK}: 5 points" in m for _, m in log.lines)
    # ... and refused like any other when it comes too near
    raw.plan_to_pose = lambda pos, quat, start: types.SimpleNamespace(
        success=True, message="", t=np.linspace(0, 2, 5), q=path(0.25), qd=np.zeros((5, 7))
    )
    plan = arm.plan_to_pose((0.5, 0, 0.3), (0, 0, 0, 1), raw.q)
    res = arm.execute_joint_trajectory(
        [], [(t, q, qd) for t, q, qd in zip(plan.t, plan.q, plan.qd, strict=True)]
    )
    assert res.error_code == mg.REFUSED_CODE and "needs 10 cm" in res.error_string
    assert len(raw.sent) == 1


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


# ------------------------------------------------------------------ cuRobo's IK: a goal, checked


class NoGoal:
    def goal(self, T_S_cam, q_seed):
        return None, "J4 at -142 deg, near its limit"

    def level(self, plan, boxes=(), speed_scale=1.0):
        return lvl.Levelled(plan, (0.0, 0.0), (0.0, 0.0), "a stand-in")

    def blocked(self, qs, boxes):
        return ""


def test_the_approach_look_at_takes_curobos_ik_only_as_a_checked_goal(fake_body):
    raw, arm, log = guarded(fake_body)
    got = lvl.plan_lookat(arm, NoGoal(), np.eye(4), np.eye(4), raw.q, (), 0.5, log, free_ik=False)
    assert got.success and np.allclose(got.q[-1], 0.05) and raw.sent == []
    assert any(f"move [preview] look-at: by {lvl.CUROBO_IK}" in m for _, m in log.lines)
    # its path too near the user: refused, nothing sent
    raw.plan_to_pose = lambda pos, quat, start: types.SimpleNamespace(
        success=True, message="", t=np.linspace(0, 2, 5), q=path(0.25), qd=np.zeros((5, 7))
    )
    got = lvl.plan_lookat(arm, NoGoal(), np.eye(4), np.eye(4), raw.q, (), 0.5, log, free_ik=False)
    assert not got.success and "needs 10 cm" in got.message and raw.sent == []
    # no guard to check it with: never asked for
    bare = FakeArm()
    bare.plan_to_pose = lambda *a, **k: pytest.fail("cuRobo's IK with nothing to check it")
    got = lvl.plan_lookat(bare, NoGoal(), np.eye(4), np.eye(4), bare.q, (), 0.5, log,
                          free_ik=False)  # fmt: skip
    assert not got.success and "no local IK goal" in got.message
    got = lvl.plan_lookat(arm, None, np.eye(4), np.eye(4), raw.q, (), 0.5, log, free_ik=False)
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
    a._settle = lambda *a, **k: None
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
    assert plan is not None and len(executed) == 1
    assert executed[0][1] == "approach: the aim (the local IK)"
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


def test_the_forearm_rule_is_its_floor_or_a_nearer_start():
    # approach_forearm_goal_min_m (4.5 cm) for every move; one starting nearer: its start less 5 mm
    assert body_layers.forearm_need(0.20) == pytest.approx(body_layers.FOREARM_GOAL_MIN_M)
    assert body_layers.forearm_need(0.052) == pytest.approx(0.045)
    # a look-at further off makes no later move harder (twin a11a104: 8.2 cm made it need 7.7)
    assert body_layers.forearm_need(0.082) == pytest.approx(0.045)
    assert body_layers.forearm_need(0.03) == pytest.approx(0.025)  # from where the arm is
    assert body_layers.forearm_need(0.003) == 0.0
    assert body_layers.forearm_need(0.20, goal_m=0.06) == pytest.approx(0.06)
    assert body_layers.forearm_goal_ok(0.046) and not body_layers.forearm_goal_ok(0.044)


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
    assert got.ok and got.forearm_need == pytest.approx(0.045)
    over = out.copy()
    over[:, 1] = [0.0, -0.01, -0.03, 0.05, 0.10]  # 2.2 cm over it on the way: the twin's line
    with pytest.raises(mg.MoveRefused, match="forearm"):
        guard.check(over, "approach: the line to the intermediate", "stream")
    with pytest.raises(mg.MoveRefused, match="forearm"):  # and its reverse, the back-out
        guard.check(over[::-1], "approach: the line, reversed", "back-out")
    lines = [m for _, m in log.lines]
    assert all("forearm " in m and "needs 4.5" in m for m in lines)


def test_a_goal_near_the_forearm_is_refused_though_its_path_is_never_nearer(fake_forearm):
    log = Log()
    guard = mg.MoveGuard(log, forearm=fake_forearm)
    guard._sim = object()
    to_goal = np.zeros((5, 7))
    to_goal[:, 1] = np.linspace(0.0, -0.033, 5)  # 5.2 cm closing steadily to 1.9 at its end
    got = guard.measure(to_goal)
    assert got.forearm_m == pytest.approx(got.forearm_end_m)  # never nearer than its end
    with pytest.raises(mg.MoveRefused, match="needs 4.5 cm: approach_forearm_goal_min_m 4.5"):
        guard.check(to_goal, "look-at: to candidate 5's goal", "preview")
    assert guard.goal(to_goal[-1])[1] == "1.9 cm from the user's forearm (a goal needs 4.5)"
    # a goal at the floor: its path may come to it
    ok = to_goal.copy()
    ok[:, 1] = np.linspace(0.0, -0.007, 5)  # 4.5 cm
    assert guard.check(ok, "look-at: to a goal 4.5 cm off", "preview").ok
    assert guard.goal(ok[-1])[1] == ""
    # from a start nearer than the floor (1.9 cm, where the arm is): no nearer than 1.4
    back = np.zeros((3, 7))
    back[:, 1] = [-0.033, -0.031, -0.030]
    assert guard.check(back, "approach: back toward the look-at", "back-out").ok
    closer = back.copy()
    closer[:, 1] = [-0.033, -0.036, -0.040]  # 1.9 cm closing to 1.2
    with pytest.raises(mg.MoveRefused, match="its start's 1.9 less 5 mm"):
        guard.check(closer, "closer", "back-out")
    # from a look-at 8.2 cm off, a path down to 7.5 (twin a11a104's elbow-up paths, refused there
    # at a need of 7.7) passes: the floor is the rule, not the start
    far = np.zeros((3, 7))
    far[:, 1] = [0.030, 0.023, 0.040]
    assert guard.check(far, "approach: to the intermediate (J2 first)", "plan").ok


class TwoGoals:
    """A Level stand-in whose goals() offers goals at the given J2s (the fake forearm's distance:
    5.2 cm + J2), each with a J1 travel."""

    def __init__(self, goals):
        self.g = goals

    def goals(self, T_S_cam, q_start, seeds=()):
        return [(n, np.asarray(q_start) + np.r_[t, j2, 0, 0, 0, 0, 0]) for n, j2, t in self.g]


def test_look_at_goals_rank_by_camera_shift_past_the_forearm_margin(fake_forearm):
    raw, log = FakeArm(), Log()
    guard = mg.MoveGuard(log, forearm=fake_forearm)
    guard._sim = object()
    arm = mg.GuardedArm(raw, guard)
    lv = TwoGoals([("near", -0.033, 0.0), ("4.7 cm", -0.005, 0.0), ("5.0 cm", -0.002, 0.0),
                   ("6.2 cm", 0.01, 0.3), ("15 cm", 0.098, 0.1)])  # fmt: skip
    goals, whys = lvl.rank_goals(arm, lv, np.eye(4), raw.q, shift=0.05)
    # past 5.5 cm (the floor + 1 cm) the forearm doesn't rank: the least travel; the rest after,
    # the furthest from it first
    assert [g.name for g in goals] == ["15 cm", "6.2 cm", "5.0 cm", "4.7 cm"]
    assert len(whys) == 1 and whys[0].startswith("near goal: 1.9 cm")
    assert goals[1].forearm_m == pytest.approx(0.062) and goals[1].shift == 0.05
    # across the look-at's candidates (twin a11a104): the least camera shift wins over the
    # furthest from the forearm (candidate 10, 0.10 m, 8.2 cm); 5.3 cm (candidate 0) ranks after
    g = [lvl.Goal("c10", HOME, 0.082, 0.42, 0.10, True),
         lvl.Goal("c4", HOME, 0.069, 0.38, 0.05, True),
         lvl.Goal("c0", HOME, 0.053, 0.66, 0.0, False)]  # fmt: skip
    assert [x.name for x in sorted(g, key=lvl.Goal.key)] == ["c4", "c10", "c0"]


def test_a_refused_way_to_the_intermediate_looks_again_from_the_least_shifted_look_at(fake_body):
    """twin a11a104: from the look-at shifted 10 cm the line and every planned move to the
    intermediate came within 2 cm of the door; once per grab, the arm goes back (checked) to the
    look-at goal with the least camera shift and the approach starts again from there."""
    from test_approach import CFG

    raw, arm, log = guarded(fake_body)
    executed = []
    c10 = lvl.Goal("c10", np.r_[0.0, 0.02, 0, 0, 0, 0, 0], 0.082, 0.4, 0.10, True)
    c4 = lvl.Goal("c4", np.r_[0.0, 0.05, 0, 0, 0, 0, 0], 0.069, 0.4, 0.05, True)
    c0 = lvl.Goal("c0", np.r_[0.0, 0.04, 0, 0, 0, 0, 0], 0.053, 0.6, 0.0, False)
    v = types.SimpleNamespace(
        _arm=arm, _level=NoGoal(), _front=front(origin=(0.97, 0.0, 0.27)),
        lookat_ranked=[(c4, 4, None, None), (c10, 10, None, None), (c0, 0, None, None)],
        lookat_chosen=c10, _lookat_speed_scale=lambda: 0.5,
        _execute=lambda plan, label, speed_scale=None: executed.append((plan, label)),
    )  # fmt: skip
    a = object.__new__(bf.ApproachViews)
    a._v, a._log, a._own_cfg, a._relooked = v, Log(), CFG, False
    assert not a._relook("arm_half_arm_2_link 7.5 cm from forearm/0")  # not the fridge: no
    assert a._relook("1.0 cm from arm_robotiq_85_left_finger_link vs fridge_peering_door")
    ((plan, label),) = executed
    assert np.allclose(plan.q[-1], c0.q) and v.lookat_chosen is c0  # the least shift
    assert "back to another look-at, the c0 goal" in label
    assert any("move [preview] look-at: to the c0 goal" in m for _, m in log.lines)
    assert not a._relook("fridge_peering_door")  # once per grab
    a._relooked, v.lookat_chosen = False, c0
    assert not a._relook("fridge_peering_door")  # none less shifted


def _tied_lookats(arm, executed):
    """Twin run 28's ranking (185af02): candidate 4 twice (two seeds, one camera pose), 6 and 2 all
    0.05 m; 8 at 0.10. Candidate 4's first goal chosen."""
    c4a = lvl.Goal("c4a", np.r_[0.0, 0.05, 0, 0, 0, 0, 0], 0.069, 0.38, 0.05, True)
    c4b = lvl.Goal("c4b", np.r_[0.0, 0.06, 0, 0, 0, 0, 0], 0.081, 0.42, 0.05, True)
    c6 = lvl.Goal("c6", np.r_[0.0, 0.04, 0, 0, 0, 0, 0], 0.067, 0.70, 0.05, True)
    c2 = lvl.Goal("c2", np.r_[0.0, 0.03, 0, 0, 0, 0, 0], 0.066, 0.68, 0.05, True)
    c8 = lvl.Goal("c8", np.r_[0.0, 0.02, 0, 0, 0, 0, 0], 0.068, 0.70, 0.10, True)
    v = types.SimpleNamespace(
        _arm=arm, _level=NoGoal(), _front=front(origin=(0.97, 0.0, 0.27)),
        lookat_ranked=[(c4a, 4, None, None), (c4b, 4, None, None), (c6, 6, None, None),
                       (c2, 2, None, None), (c8, 8, None, None)],
        lookat_chosen=c4a, _lookat_speed_scale=lambda: 0.5,
        _execute=lambda plan, label, speed_scale=None: executed.append((plan, label)),
    )  # fmt: skip
    return v, c6


def test_a_tie_on_camera_shift_looks_again_from_the_next_candidate_not_the_same_one(fake_body):
    """Twin run 28: the ride from candidate 4's line was refused at the door; the re-look goes to
    candidate 6 (tied on 0.05 m, ranked next among other camera poses), not candidate 4's other
    seed (the same camera pose: the line holds its orientation) nor 8 (more shifted)."""
    from test_approach import CFG

    raw, arm, log = guarded(fake_body)
    executed = []
    v, c6 = _tied_lookats(arm, executed)
    a = object.__new__(bf.ApproachViews)
    a._v, a._log, a._own_cfg, a._relooked = v, Log(), CFG, False
    assert a._relook("arm_bracelet_link vs fridge_peering_door 23 mm in cuRobo's spheres")
    ((plan, label),) = executed
    assert np.allclose(plan.q[-1], c6.q) and v.lookat_chosen is c6
    assert "back to another look-at, the c6 goal" in label


def _session_with_tied_lookats(fake_body, monkeypatch, ride_b, window=(0.0, 0.22)):
    """An ApproachViews session on twin run 28's tied look-ats (_tied_lookats), every check faked:
    the line from any look-at clears; the arm riding with the chair from look-at joints q meets
    the door at ride_b(q) (cuRobo's spheres, the grab's start test). (a, v, c6, item, executed,
    rides): rides the look-at each ride was checked from (q[1] names it), in order."""
    from test_approach import CFG

    raw, arm, log = guarded(fake_body)
    raw.ee_state = lambda: types.SimpleNamespace(position=(0.5, 0.0, 0.4), orientation=(0, 0, 0, 1))
    executed, rides = [], []
    v, c6 = _tied_lookats(arm, executed)
    raw.raw_joints = lambda: np.asarray(v.lookat_chosen.q, dtype=float)
    v._lookup = lambda a, b: np.eye(4)
    v._cfg = {}
    line = types.SimpleNamespace(s_end=0.38, at=lambda s: np.array([0.5, 0.0, 0.4]))
    monkeypatch.setattr(bf.ap, "intermediate_line", lambda *a: (line, ""))
    monkeypatch.setattr(bf.ap, "chair_room", lambda *a: (0.4, "approach_base_max_m"))
    monkeypatch.setattr(bf.ap, "chair_yaw_ok", lambda *a: "")
    monkeypatch.setattr(bf.ap, "pregrasp_b", lambda *a: 0.38)
    monkeypatch.setattr(
        bf.ap, "corridor", lambda line, s0, p, ik, *a, **k: types.SimpleNamespace(
            ok=True, s_max=0.38, joints=[(0.0, ik.seed), (0.38, ik.seed)], min_clear=0.03,
            where="", why="")
    )  # fmt: skip
    names = {round(float(g.q[1]), 2): g.name for g, *_ in v.lookat_ranked}

    def ride_check(q, b, clearance, min_clear):
        rides.append(names[round(float(q[1]), 2)])
        why = "arm_bracelet_link vs fridge_peering_door 19 mm in cuRobo's spheres 1.9 cm"
        return types.SimpleNamespace(b_max=ride_b(q), why=why, min_clear=0.0, where="")

    monkeypatch.setattr(bf.ap, "ride_check", ride_check)

    class Corridor:
        def __init__(self, front, cfg, u, seed, *a, **k):
            self.ik = types.SimpleNamespace(seed=np.asarray(seed, dtype=float))
            self.clearance = None

        def tool_pose(self, q):
            return np.array([0.5, 0.0, 0.4]), np.eye(3)

        def close(self):
            pass

    monkeypatch.setattr(bf, "SimCorridor", Corridor)
    a = object.__new__(bf.ApproachViews)
    a._v, a._log, a._own_cfg, a._io = v, Log(), CFG, None
    a.p = bf.ap.ApproachParams(base_enabled=True)
    a.base_frame, a.min_clear, a.forearm = "base_link", 0.02, ()
    a.guard = types.SimpleNamespace(forearm_goal_m=0.045)
    a._target = lambda item: (np.array([0.9, 0.0, 0.4]), None)
    a._window = lambda item, fwd, room, above: (window[0], window[1], "")
    a._with_grab_start = lambda item, fwd, above: (lambda c: c)
    item = Item("food_container_1", "food container", 0.9, (0.9, 0.0, 0.4), (0.1, 0.15, 0.08),
                0.2, 0.0, 0.0, -0.04, (0, 0, 1, 1), 0)  # fmt: skip
    return a, v, c6, item, executed, rides


def test_a_ride_refused_at_the_fridge_runs_the_approach_again_from_the_other_look_at(
    fake_body, monkeypatch
):
    """The session: the line from the look-at clears, but the arm riding with the chair meets the
    door (cuRobo's spheres, the grab's start test) before the grab reaches the item: once, back to
    the next look-at and the whole approach again from there; refused again, nothing more."""
    a, v, c6, item, executed, rides = _session_with_tied_lookats(
        fake_body, monkeypatch, lambda q: 0.0
    )
    assert a.grab(item) is None
    # every tied look-at's ride as deep (none deeper): this one, then the refusal's re-look
    assert rides == ["c4a", "c6", "c2", "c4a", "c6"] and len(executed) == 1
    assert "meets the fridge before the grab reaches" in a._v.grab_why


def test_grab_goes_first_to_the_tied_look_at_the_chair_rides_deepest_from(fake_body, monkeypatch):
    """Twin run 33 (6e92832): candidate 4 chosen (tied with 6 and 2 on 0.05 m); its ride stopped
    at the door with the chair 16-17 cm in, and the pre-grasp from there was 9.5-9.8 cm from the
    lap. Candidate 6's ride (run 31) went 28 cm. At Grab, before anything moves, the rides from the
    tied look-ats are checked and the arm goes to the deepest one first, then the approach."""
    deep = {0.05: 0.20, 0.04: 0.33, 0.03: 0.10}  # c4a, c6, c2 (q[1])
    a, v, c6, item, executed, rides = _session_with_tied_lookats(
        fake_body, monkeypatch, lambda q: deep[round(float(q[1]), 2)], window=(0.35, 0.40)
    )
    assert a.grab(item) is None  # the fake's window needs 35 cm: refused after the re-look
    ((plan, label),) = executed
    assert np.allclose(plan.q[-1], c6.q) and v.lookat_chosen is c6
    assert "back to another look-at, the c6 goal" in label
    assert rides == ["c4a", "c6", "c2", "c6"]  # checked from each, then the approach from c6
    lines = [m for _, m in a._log.lines]
    assert any("the chair goes 30.0 cm in from it, 17.0 from this one" in m for m in lines)
    assert any("from look-at candidate 2, the c2 goal" in m and "7.0 cm in" in m for m in lines)


def test_grab_stays_at_its_look_at_when_no_tied_one_rides_deeper(fake_body, monkeypatch):
    """Within DEEPER_LOOKAT_M the chosen look-at stays: no move before the approach."""
    deep = {0.05: 0.20, 0.04: 0.205, 0.03: 0.10}
    a, v, c6, item, executed, rides = _session_with_tied_lookats(
        fake_body, monkeypatch, lambda q: deep[round(float(q[1]), 2)], window=(0.35, 0.40)
    )
    a.grab(item)
    assert rides[:4] == ["c4a", "c6", "c2", "c4a"]


def test_look_at_ties_on_camera_shift_rank_by_joint_travel_whatever_the_scan_start():
    """Twin runs 31 and 33 at one park: candidates 4 and 6 both "0.05 m" shifted, ranked 6 then 4
    in one and 4 then 6 in the other (fractions of a mm apart). Rounded to SHIFT_TIE_M the tie is
    broken by joint travel, the same way every time."""
    c4 = lvl.Goal("c4", np.zeros(7), 0.068, math.radians(22), 0.0500004, True)
    c6 = lvl.Goal("c6", np.zeros(7), 0.067, math.radians(41), 0.0499996, True)
    c0 = lvl.Goal("c0", np.zeros(7), 0.07, math.radians(50), 0.0, True)
    for order in ([c4, c6, c0], [c6, c4, c0], [c0, c6, c4]):
        assert [g.name for g in sorted(order, key=lambda g: g.key())] == ["c0", "c4", "c6"]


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


# ------------------------------------------------------------------ the free-spinning joints (twin)

# twin 12-08, c904d3b: the look-at's joints, and the line's end as the sim's IK gave it (J3 wrapped
# to +3.0149 for -3.2683): checked as given, J3 swept +330 deg through the person
TWIN_Q0 = np.array([0.5236, -1.9579, -2.7498, -2.1849, -0.3495, -1.3180, 1.9323])
TWIN_Q1 = np.array([0.1060, -0.7997, 3.0149, -2.2469, -0.9127, 0.0893, 2.3498])
J3_END = 3.0149 - 2 * math.pi  # -3.2683


def test_the_twin_line_end_is_unwrapped_where_a_path_is_checked(fake_body):
    q = body_layers.unwrap([TWIN_Q0, TWIN_Q1])
    assert q[-1][2] == pytest.approx(J3_END, abs=1e-4) and np.allclose(q[0], TWIN_Q0)
    dense = body_layers.densify([TWIN_Q0, TWIN_Q1])
    assert np.max(np.abs(np.diff(dense, axis=0))) <= body_layers.DENSE_STEP_RAD + 1e-9
    assert dense[:, 2].min() >= J3_END - 1e-6 and dense[:, 2].max() <= TWIN_Q0[2] + 1e-6
    # J5's 32 deg (J3's is 30 the short way, 330 the long)
    assert body_layers.largest_continuous_step([TWIN_Q0, TWIN_Q1]) == pytest.approx(0.5632, 1e-3)
    # the guard checks the short way: J6's 81 deg sets the points (J3's 330 would set 166)
    got = mg.MoveGuard(Log(), fake_body).check([TWIN_Q0, TWIN_Q1], "approach: the line", "line")
    assert got.points == 1 + math.ceil((TWIN_Q1[5] - TWIN_Q0[5]) / body_layers.DENSE_STEP_RAD)


def test_a_half_turn_step_on_a_free_joint_is_refused(fake_body):
    q = np.zeros((2, 7))
    q[1, 6] = math.radians(175.0)  # which way the driver turns J7 is not clear
    with pytest.raises(mg.MoveRefused, match="free-spinning joint steps 175 deg"):
        mg.MoveGuard(Log(), fake_body).check(q, "a move", "plan")


def test_the_corridors_ik_and_joint_paths_go_the_short_way():
    wrap = lambda a, b: (np.asarray(b) - np.asarray(a) + math.pi) % (2 * math.pi) - math.pi  # noqa: E731
    c = object.__new__(bf.SimCorridor)
    c.sim = types.SimpleNamespace(
        solve_ik=lambda scene, rb, pos, quat, seed: (TWIN_Q1.copy(), 0.0),
        short_delta=wrap,
        MAX_STEP_JUMP_DEG=180.0,
    )
    c.scene = c.rb = None
    c.seed, c.start, c.lv = TWIN_Q0.copy(), TWIN_Q0.copy(), None
    q = c.ik((0.5, 0.0, 0.4), (0, 0, 0, 1))
    assert q[2] == pytest.approx(J3_END, abs=1e-4)  # the IK's +3.0149, on the seed's turn
    for _, p in bf.joint_paths(TWIN_Q0, TWIN_Q1):
        assert p.q[-1][2] == pytest.approx(J3_END, abs=1e-4)
        assert np.all(np.diff(p.q[:, 2]) <= 1e-9)  # J3 only ever goes the short way, down


# ------------------------------------------------------------------ the line as the joints checked


def line_knots(n=11, length=0.20):
    s = np.linspace(0.0, length, n)
    q = np.linspace(TWIN_Q0, body_layers.unwrap([TWIN_Q0, TWIN_Q1])[-1], n)
    q[-1] = TWIN_Q1  # the IK's wrapped reading at the end
    return [(float(a), qq) for a, qq in zip(s, q, strict=True)]


def test_the_line_runs_as_the_joints_the_corridor_checked():
    knots = line_knots()
    p = bf.line_joint_path(knots, TWIN_Q0, speed=0.10)
    assert np.allclose(p.q[0], TWIN_Q0) and p.q[-1][2] == pytest.approx(J3_END, abs=1e-4)
    dt = np.diff(p.t)
    assert np.all(dt > 0) and dt.max() <= bf.LINE_DT_S + 1e-9
    assert np.allclose(p.qd[[0, -1]], 0.0)
    rates = np.abs(np.diff(p.q, axis=0)) / dt[:, None]
    assert rates.max() <= bf.LINE_JOINT_RAD_S * 1.01  # no joint faster than its cap
    assert p.t[-1] >= 1.875 * 0.20 / 0.10 - 1e-9  # the tool no faster than approach_speed
    # every point on the checked polyline: each joint between its knots' values, in order of s
    k = np.array([q for _, q in knots])
    k[-1] = body_layers.unwrap([TWIN_Q0, TWIN_Q1])[-1]
    lo, hi = k.min(axis=0) - 1e-9, k.max(axis=0) + 1e-9
    assert np.all((p.q >= lo) & (p.q <= hi))


def test_back_along_starts_where_the_arm_stopped_and_ends_at_the_look_at():
    p = bf.line_joint_path(line_knots(), TWIN_Q0, speed=0.10)
    mid = len(p.q) // 2
    q_now = p.q[mid].copy()
    q_now[2] += 2 * math.pi  # as the driver reports it: another turn
    b = bf.back_along(p, q_now, slow=2.0)
    assert np.allclose(b.q[0], p.q[mid]) and np.allclose(b.q[-1], TWIN_Q0)
    assert np.all(np.diff(b.t) > 0) and np.allclose(b.qd[[0, -1]], 0.0)
    assert b.t[-1] >= (p.t[mid] - p.t[0]) * 2.0 - 1e-9  # at the exit speed's pace
    assert np.all(np.diff(b.q[:, 1]) <= 1e-9)  # J2 straight back the way it came
    assert bf.back_along(p, TWIN_Q0) is None  # still at the look-at: nothing to do


def test_a_planned_move_runs_at_the_pace_it_was_planned_for():
    plan = types.SimpleNamespace(
        t=np.array([0.0, 1.0]), q=np.zeros((2, 7)), qd=np.ones((2, 7)), message=""
    )
    p = bf.at_pace(plan, 0.3)
    assert p.t[-1] == pytest.approx(1.0 / 0.3) and np.allclose(p.qd, 0.3)


# ------------------------------------------------------------------ the look-at under the guard


class LocalGoal:
    """A Level stand-in: the goal 0.2 rad of J2 from the seed; nothing in the fridge hit."""

    def __init__(self, j2=0.2):
        self.j2 = j2

    def goal(self, T_S_cam, q_seed):
        return np.asarray(q_seed, dtype=float) + np.r_[0.0, self.j2, 0, 0, 0, 0, 0], ""

    def level(self, plan, boxes=(), speed_scale=1.0):
        return types.SimpleNamespace(plan=plan)

    def blocked(self, qs, boxes):
        return ""


def test_the_guarded_look_at_takes_a_checked_joint_path_when_curobo_has_no_plan(fake_body):
    raw, arm, log = guarded(fake_body)
    raw.plan_to_joints = lambda *a, **k: types.SimpleNamespace(
        success=False, message="GRAPH_FAIL: start in collision (armrest)"
    )
    raw.plan_to_pose = lambda *a, **k: types.SimpleNamespace(success=False, message="IK_FAIL")
    got = lvl.plan_lookat(arm, LocalGoal(0.05), np.eye(4), np.eye(4), raw.q, (), 0.5, log,
                          free_ik=False)  # fmt: skip
    assert got.success and np.allclose(got.q[-1], np.r_[0.0, 0.05, 0, 0, 0, 0, 0])
    assert any("move [preview] look-at: to the local IK goal (" in m and ") by a joint line" in m
               for _, m in log.lines)  # fmt: skip
    # every way to it within 10 cm of the person: refused, nothing sent
    got = lvl.plan_lookat(arm, LocalGoal(0.25), np.eye(4), np.eye(4), raw.q, (), 0.5, log,
                          free_ik=False)  # fmt: skip
    assert not got.success and "clears the user" in got.message and raw.sent == []


def test_home_under_the_guard_is_a_checked_plan_to_the_home_joints(fake_body):
    from fridge_peering_mode import arm_views as av

    raw, arm, log = guarded(fake_body)
    raw.q = np.array([0.0, 0.05, 3.0, 0, 0, 0, 0])
    v = object.__new__(av._ArmMoves)
    v._arm, v._log, v.home_preset = arm, log, "home"
    v.curobo_speed = 0.6  # node.PARAMS' curobo_speed_scale
    v._ctx = types.SimpleNamespace(checkpoint=lambda: None)
    v._base_ok = lambda: None
    v.home_joints = np.array([0.0, 0.0, -3.0, 0, 0, 0, 0])  # J3 0.28 rad the short way
    assert v._go_home() is True  # never go_to_preset (FakeArm fails the test if called)
    assert raw.planned[-1][2] == pytest.approx(-3.0 + 2 * math.pi)
    assert raw.speeds[-1] == pytest.approx(0.6)  # curobo_speed_scale, not go_to's 0.3
    assert any("move [plan] home" in m for _, m in log.lines)
    v.home_joints = None
    assert v._go_home() is False


def test_a_zip_of_points_is_checked_and_sent_whole(fake_body):
    """microwave_grab's take-out passes zip(t, q, qd): one pass only (twin run 28, 031bc20)."""
    raw, arm, log = guarded(fake_body)
    plan = arm.plan_to_pose((0.5, 0, 0.3), (0, 0, 0, 1), raw.q)
    with arm.labelled("take-out", "the take-out's approach"):
        res = arm.execute_joint_trajectory([], zip(plan.t, plan.q, plan.qd, strict=True))
    assert res.error_code == 0 and len(raw.sent) == 1 and len(raw.sent[0]) == 5


@pytest.mark.parametrize(
    "why, holding",
    [
        ("the gripper closed to 0.983 (grab_container_empty_grip 0.97): nothing between the "
         "fingers, not lifting; reopened to 0.50", False),
        ("STOPPED in the oven: the fingers are still moving", True),
    ],
)  # fmt: skip
def test_a_take_outs_miss_backs_out_the_way_it_went_not_as_holding(why, holding, monkeypatch):
    """After a take-out's miss the gripper is back at the opening it reached in with (0.5, past
    GRIP_HOLDING): the back-out is the grab's recording reversed, not grab_return's way with the
    lift kept; any other stop with the fingers at 0.5 is taken as holding, as before."""
    a = object.__new__(bf.ApproachViews)
    arm = types.SimpleNamespace(gripper_state=lambda: types.SimpleNamespace(position=0.5))
    a._v = types.SimpleNamespace(_arm=arm, _front=front(origin=(0.97, 0.0, 0.27)))
    a._log, replayed = Log(), []
    a._show_phase = lambda item, phase: None
    a._unaim = lambda: None
    a._lift = lambda: 0.02
    a._replay = lambda way, label, paced=False: replayed.append(label)
    monkeypatch.setattr(bf.ap, "grab_return", lambda *a: ([(0.0, np.zeros(7))], ""))
    grec = types.SimpleNamespace(
        rec=[(0.0, np.zeros(7), np.zeros(3)), (1.0, np.ones(7), np.ones(3))]
    )
    a._grab_stopped(types.SimpleNamespace(cls="food container"), grec, Exception(why))
    assert replayed == [
        "approach: the stopped grab, reversed (holding)" if holding
        else "approach: the stopped grab, reversed"
    ]  # fmt: skip


def test_go_to_joint_config_to_where_the_arm_stands_plans_and_sends_nothing(fake_body):
    raw, arm, log = guarded(fake_body)
    raw.q = np.array([0.1, 0.12, 0, 0, 0, 0, 2 * math.pi - 1e-4])  # J7 wrapped: the same place
    assert arm.go_to_joint_config(np.array([0.1, 0.1205, 0, 0, 0, 0, 0])) is True
    assert raw.planned == [] and raw.sent == []
    assert any("nothing planned or sent" in m for _, m in log.lines)
    # a goal further than AT_GOAL_RAD on any joint: planned and sent as before
    assert arm.go_to_joint_config(np.array([0.1, 0.12 + 2 * mg.AT_GOAL_RAD, 0, 0, 0, 0, 0]))
    assert len(raw.planned) == 1 and len(raw.sent) == 1


def test_knot_clearances_uses_sphere_checker_and_pace_of():
    from fridge_peering_mode import body_layers as bl
    from fridge_peering_mode import routes

    sc = object.__new__(bl.SphereBodyChecker)
    sc._links = ["arm_half_arm_1_link", "arm_spherical_wrist_1_link"]
    sc._spheres_world = lambda q: (
        np.broadcast_to(np.array([[0.4, 0.0, 0.5], [0.6, 0.0, 0.6]]), (q.shape[0], 2, 3)).copy(),
        np.array([0.05, 0.04]),
    )
    guard = mg.MoveGuard(Log(), forearm=bl.forearm_boxes([0.3, 0.0, 0.1, 0.2, 0.1, 0.1]))
    guard._sphere_checker = sc
    p_arr, f_arr = guard.knot_clearances(np.zeros((5, 7)))
    assert p_arr.shape == (5,) and f_arr.shape == (5,)
    pace = routes.Pace.of(
        {"approach_route_fast_mps": 0.28, "approach_route_fast_joint_rad_s": 1.15}, guard
    )
    v, w = pace.limits(np.zeros((5, 7)), np.linspace(0.0, 0.5, 5))
    assert v.shape == (4,) and w.shape == (4,) and v[0] > pace.v_slow


def test_plan_curobo_route_retries_busy_and_paces(monkeypatch):
    from fridge_peering_mode import grab_recovery as gr
    from fridge_peering_mode import routes

    monkeypatch.setattr(gr.time, "sleep", lambda _s: None)

    class FakeLv:
        def cameras(self, qs):
            n = len(qs)
            T = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
            T[:, 0, 3] = 0.25 + 0.30 * np.linspace(0, 1, n)
            return T

    class FakeGuard:
        def measure(self, q, remember=False, checkpoint=None):
            return types.SimpleNamespace(ok=True, why="", person_m=0.25, forearm_m=0.25)

    class FakeArm:
        def __init__(self):
            self.calls = 0

        def plan_to_pose(self, p, quat, q0):
            self.calls += 1
            if self.calls == 1:
                return types.SimpleNamespace(
                    success=False, message="planner busy — one plan at a time", q=[]
                )
            q = np.linspace(q0, q0 + np.array([0.2, 0.3, 0, 0.1, 0, 0.2, 0]), 15)
            return types.SimpleNamespace(success=True, message="ok", q=q)

    class FakeWorld:
        def __init__(self):
            self.pushed = 0

        def push(self, boxes, label):
            self.pushed += 1
            return True

    rec = gr.Recovering()
    arm, world = FakeArm(), FakeWorld()
    cfg = {
        "approach_route_fast_mps": 0.28,
        "approach_route_fast_joint_rad_s": 1.15,
        "obstacle_body_depth_m": 0.37,
        "obstacle_wall_m": 0.04,
        "obstacle_cabinet_gap_m": 0.03,
        "obstacle_cabinet_wall_m": 0.05,
        "obstacle_cabinet_top_m": 0.06,
        "obstacle_cabinet_front_m": 0.05,
        "door_hinge_side": "left",
        "door_open_deg": 180.0,
        "door_width_m": 0.45,
        "door_depth_m": 0.11,
        "door_slab_m": 0.04,
        "door_pin_behind_face_m": 0.02,
        "model_door": False,
    }
    rec.a = types.SimpleNamespace(
        _cfg=cfg,
        _log=Log(),
        _io=None,
        guard=FakeGuard(),
        _v=types.SimpleNamespace(_arm=arm, _level=FakeLv(), _T_cam_G=np.eye(4), _world=world),
    )
    item = types.SimpleNamespace(item_id="food_1")
    fr = front(origin=(0.9, 0.0, 0.4))
    T_pre = np.eye(4)
    T_pre[:3, 3] = [0.50, 0.0, 0.35]
    pace = routes.Pace.of(cfg, rec.a.guard)
    r = rec._plan_curobo_route(
        item, np.zeros(7), np.eye(4), T_pre, np.array([1.0, 0.0, 0.0]), pace, lambda: None, front=fr
    )
    assert r is not None and r.variant == "curobo:plan_to_pose" and r.at_pre_look
    assert arm.calls == 2 and world.pushed == 1 and r.path.t[-1] > 0.0
