"""grasp.grab's hybrid route: cuRobo to the pre-grasp (a joint goal: the IK solution nearest the view's joints), a
streamed straight push, a streamed raise straight up."""

import numpy as np
import pytest
from capability_engine.arm import Plan
from test_ring import CENTRE, VIEW_POS, FakeArm, FakeCamera, FakeModel, frames

from grab_container import grasp, route_check

Q_PRE = [0.1, 0.2, 0.3, -2.4, 0.5, 0.6, 0.7]


class HybridArm(FakeArm):
    def robot_description(self):
        return "<robot/>"

    def raw_joints(self):
        return [0.0] * 7

    def go_to_joint_config(self, q, label, **kw):
        self.moves.append((label, list(q), kw))
        return True


def run(monkeypatch, arm, stream_stop=None, reachable=lambda pre_back: True, **motion):
    cam, pushed, asked = FakeCamera(frames([CENTRE] * grasp.N_FRAMES)), [], []

    def stream_move(arm_, path, quat, speed, label, log, rot=None, **kw):
        pushed.append((label, path, quat, speed, kw, grasp.stream.STOP_FORCE_N))
        if stream_stop:
            raise grasp.stream.Abort(stream_stop)
        return {}

    def nearest_pre(model, pre, quat, q_now, **kw):
        asked.append(np.asarray(pre))
        if not reachable(len(asked)):
            raise grasp.Abort(
                "approach: no pre-grasp within 100 deg of the view's joints (none solved) -- HOLDING HERE"
            )
        return Q_PRE, 0.5

    monkeypatch.setattr(grasp.stream, "stream_move", stream_move)
    monkeypatch.setattr(grasp, "nearest_pre", nearest_pre)
    monkeypatch.setattr(route_check, "ToolModel", lambda description: object())
    out = grasp.grab(arm, cam, FakeModel(cam), True, lambda s: None, lambda *a, **k: None, VIEW_POS, "hybrid", **motion)
    return out, pushed, asked


def test_hybrid_goes_to_the_nearest_pre_grasp_joints_pushes_straight_in_and_lifts_straight_up(monkeypatch):
    arm = HybridArm()
    motion = {"control_mode": 1, "gains": "medium"}
    stop = grasp.stream.STOP_FORCE_N
    out, pushed, asked = run(monkeypatch, arm, **motion)
    assert out["raised"] and out["route"] == "hybrid"
    assert arm.grips == [grasp.GRIP_OPEN, grasp.GRIP_CLOSE]
    ((a_label, a_q, a_kw),) = arm.moves  # the one planned move: view -> pre-grasp, a joint goal
    assert (a_label, a_q, a_kw) == ("approach: view -> pre-grasp", Q_PRE, motion)
    (p_label, push, p_quat, p_speed, p_kw, p_stop), (r_label, lift, r_quat, r_speed, r_kw, r_stop) = pushed
    assert (p_label, r_label, p_kw, r_kw) == ("push", "raise", {}, {})  # both ee_twist
    assert p_speed == pytest.approx(grasp.STREAM_SPEED_SCALE * grasp.STREAM_APPROACH_SPEED_MPS)
    assert r_speed == pytest.approx(grasp.STREAM_SPEED_SCALE * grasp.HYBRID_RAISE_SPEED_MPS)
    approach = np.asarray(out["approach"])
    assert np.allclose(push.p1, out["grasp_point"]) and np.allclose(push.p0, asked[0])
    assert np.allclose((push.p1 - push.p0) / grasp.HYBRID_STANDOFF_M, approach)  # 8 cm straight in along the approach
    assert np.allclose(lift.p0, out["grasp_point"]) and np.allclose(lift.p1 - lift.p0, [0, 0, grasp.HYBRID_RAISE_M])
    assert np.allclose(r_quat, p_quat)  # lifted as gripped: no leveling turn
    assert (p_stop, r_stop) == (stop, grasp.HYBRID_RAISE_STOP_FORCE_N) and grasp.stream.STOP_FORCE_N == stop


def test_hybrid_raise_stop_holds_and_restores_the_force_stop(monkeypatch):
    arm = HybridArm()
    stop = grasp.stream.STOP_FORCE_N
    calls = []

    def stream_move(arm_, path, quat, speed, label, log, rot=None, **kw):
        calls.append(label)
        if label == "raise":
            raise grasp.stream.Abort("raise: force 21.0 N off its start -- stopped, HOLDING HERE")
        return {}

    monkeypatch.setattr(grasp, "nearest_pre", lambda *a, **kw: (Q_PRE, 0.5))
    monkeypatch.setattr(route_check, "ToolModel", lambda description: object())
    monkeypatch.setattr(grasp.stream, "stream_move", stream_move)
    cam = FakeCamera(frames([CENTRE] * grasp.N_FRAMES))
    out = grasp.grab(arm, cam, FakeModel(cam), True, lambda s: None, lambda *a, **k: None, VIEW_POS, "hybrid")
    assert calls == ["push", "raise"] and out["raised"] is False and grasp.stream.STOP_FORCE_N == stop
    assert arm.grips == [grasp.GRIP_OPEN, grasp.GRIP_CLOSE]  # holds the grip where it stopped


def test_hybrid_takes_a_shorter_push_when_the_arm_cannot_fold_to_the_first(monkeypatch):
    arm = HybridArm()
    out, pushed, asked = run(monkeypatch, arm, reachable=lambda n: n >= 3)  # 8 and 6 cm refused, 4 cm found
    push = pushed[0][1]
    assert len(asked) == 3 and push.length == pytest.approx(grasp.HYBRID_STANDOFFS_M[2])


def test_hybrid_refuses_at_the_view_when_no_push_length_has_a_pre_grasp(monkeypatch):
    arm = HybridArm()
    with pytest.raises(grasp.Abort, match="too close to reach .* move it further out"):
        run(monkeypatch, arm, reachable=lambda n: False)
    assert arm.grips == [] and arm.moves == []  # nothing opened or moved


def test_hybrid_holds_when_cuRobo_refuses_the_pre_grasp(monkeypatch):
    class Refuses(HybridArm):
        last_error = "go_to_joint_config ended PLANNING_FAILED"

        def go_to_joint_config(self, q, label, **kw):
            self.moves.append((label, list(q), kw))
            return False

    arm = Refuses()
    with pytest.raises(grasp.Abort, match="approach: go_to_joint_config ended PLANNING_FAILED -- HOLDING HERE"):
        run(monkeypatch, arm)
    assert arm.grips == [grasp.GRIP_OPEN] and len(arm.moves) == 1  # nothing streamed, never closed


def test_hybrid_stop_on_the_push_holds_open(monkeypatch):
    arm = HybridArm()
    with pytest.raises(grasp.Abort, match="push: force 12.5 N"):
        run(monkeypatch, arm, stream_stop="push: force 12.5 N off its start -- stopped, HOLDING HERE")
    assert arm.grips == [grasp.GRIP_OPEN] and [m[0] for m in arm.moves] == ["approach: view -> pre-grasp"]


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


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.6, 1.66])
def test_a_stream_speed_scale_that_keeps_every_streamed_move_within_5_cm_s_is_taken(scale):
    grasp.check_stream_speed_scale(scale)


@pytest.mark.parametrize("scale", [0.0, -1.0, 1.67, 1.7, 2.5, 3.0])
def test_a_stream_speed_scale_that_overspeeds_a_streamed_move_is_refused(scale):
    with pytest.raises(ValueError, match=r"must be in \(0, 1\.66\]: at 1\.66 the hybrid raise streams at 4\.98 cm/s"):
        grasp.check_stream_speed_scale(scale)
