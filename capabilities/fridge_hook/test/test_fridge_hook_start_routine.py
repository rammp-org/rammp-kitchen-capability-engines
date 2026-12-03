"""go_to_start in steps (start_routine): what moves, in which order, and what is refused."""

from types import SimpleNamespace

import numpy as np
import pytest

from fridge_hook import start_routine as S

START = np.radians([103.04, -30.7, -169.63, -123.05, 101.64, 110.04, 2.5])
REST = np.radians(S.RESTS["11-16 rest"])
COLLIDES = "MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION: [start collides with seat/scan_05 (31 mm)]"


class Arm:
    """The planner refuses any start with joint 2 below -75 deg (the upper arm in the armrest box)."""

    last_error = ""

    def __init__(self, q, move_ok=True):
        self.q, self.move_ok, self.sent = np.array(q, float), move_ok, []

    def joint_states(self):
        return SimpleNamespace(position=self.q.copy())

    def plan_to_joints(self, goal, start, **_):
        if np.degrees(start[1]) < -75:
            return SimpleNamespace(success=False, message=COLLIDES, q=np.empty((0, 7)), t=[])
        q = np.linspace(start, goal, 20)
        return SimpleNamespace(success=True, message="OK", q=q, t=np.linspace(0, 2.5, 20))

    def execute_joint_trajectory(self, names, points, **kw):
        self.sent.append(("lift", names, points, kw))
        self.q = np.array(points[-1][1])
        return SimpleNamespace(error_code=0, error_string="")

    def go_to_joint_config(self, target, label="", speed_scale=1.0):
        self.sent.append(("move", np.array(target), speed_scale))
        if self.move_ok:
            self.q = np.array(target, float)
        return self.move_ok


class Chain:
    def __init__(self, far=0.5):
        self.far = far

    def joint_points(self, q):
        return np.array([[0.0, 0.0, 0.0], [self.far, 0.0, 0.3]])


def run(arm, **kw):
    settings = dict(execute=True, step="", confirm=None, speed_scale=0.06)
    return S.run(arm, kw.pop("fk", Chain()), START, **{**settings, **kw})


def test_the_lift_moves_joint_2_alone_smoothly_to_minus_60():
    points = S.lift_points(REST)
    q = np.array([p[1] for p in points])
    qd = np.array([p[2] for p in points])
    assert np.allclose(np.delete(q, S.LIFT_JOINT, axis=1), np.delete(REST, S.LIFT_JOINT)[None])
    assert np.all(np.diff(q[:, S.LIFT_JOINT]) >= 0)  # only ever up, away from the armrest
    assert np.degrees(q[-1, S.LIFT_JOINT]) == pytest.approx(-60.0)
    assert qd[0, S.LIFT_JOINT] == 0 and abs(qd[-1, S.LIFT_JOINT]) < 1e-9
    assert np.degrees(qd.max()) < 8.0  # slow
    assert not np.any(np.delete(qd, S.LIFT_JOINT, axis=1))


def test_both_measured_rest_poses_are_recognised_and_nothing_else():
    for name, pose in S.RESTS.items():
        assert S.known_rest(np.radians(pose) + np.radians(2.0)) == name
        assert S.known_rest(np.radians(pose) + np.radians([0, 4.0, 0, 0, 0, 0, 0])) is None
    assert S.known_rest(START) is None


def test_a_dry_run_from_the_rest_names_the_lift_and_moves_nothing():
    arm = Arm(REST)
    result = run(arm, execute=False)
    assert result["executed"] is False and result["next_step"] == "lift"
    assert "31 mm inside seat/scan_05" in result["note"]
    assert arm.sent == []


def test_a_direct_goal_without_its_step_is_refused_before_anything_moves():
    arm = Arm(REST)
    with pytest.raises(S.Refused, match="step 'lift'"):
        run(arm)
    assert arm.sent == []
    arm = Arm(START - np.radians([20, 0, 0, 0, 0, 0, 0]))
    with pytest.raises(S.Refused, match="step 'move'"):
        run(arm)
    assert arm.sent == []


def test_direct_goals_run_one_step_each():
    arm = Arm(REST)
    first = run(arm, step="lift")
    assert first["next_step"] == "move" and [s[0] for s in arm.sent] == ["lift"]
    assert arm.sent[0][3]["path_tolerance"] == S.LIFT_PATH_TOL_RAD
    second = run(arm, step="move")
    assert second == {"executed": True, "next_step": "", "note": "at the fridge start pose"}
    assert [s[0] for s in arm.sent] == ["lift", "move"] and arm.sent[1][2] == 0.06
    assert np.allclose(arm.q, START)


def test_the_ui_confirms_each_step_and_a_missing_answer_stops_before_the_step():
    asked = []
    arm = Arm(REST)
    run(arm, confirm=lambda step, text: asked.append(step))
    assert asked == ["lift", "move"] and [s[0] for s in arm.sent] == ["lift", "move"]

    def no_answer(step, text):
        if step == "move":
            raise S.Refused("no confirmation")

    arm = Arm(REST)
    with pytest.raises(S.Refused):
        run(arm, confirm=no_answer)
    assert [s[0] for s in arm.sent] == ["lift"]


def test_in_collision_at_an_unknown_pose_is_refused_with_how_to_free_it():
    arm = Arm(REST + np.radians([30, 0, 0, 0, 0, 0, 0]))
    with pytest.raises(S.Refused, match="Kinova Web App") as error:
        run(arm, step="lift")
    assert "31 mm inside seat/scan_05" in str(error.value) and arm.sent == []


def test_a_plan_that_reaches_toward_the_fridge_is_refused():
    arm = Arm(START - np.radians([20, 0, 0, 0, 0, 0, 0]))
    with pytest.raises(S.Refused, match="back the wheelchair away"):
        run(arm, step="move", fk=Chain(far=0.75))
    assert arm.sent == []


def test_a_move_the_driver_stops_is_reported_as_stopped():
    arm = Arm(START - np.radians([20, 0, 0, 0, 0, 0, 0]), move_ok=False)
    with pytest.raises(S.Stopped):
        run(arm, step="move")
