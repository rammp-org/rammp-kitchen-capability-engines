"""manual_pick.py off the robot: the reach opens the gripper before it moves, the close only at the pick pose, and
the lift only after a close that held."""

from types import SimpleNamespace

import numpy as np
import pytest

from microwave_grab import manual_pick as mp

POSE = [0.1624, 0.2947, -2.7847, -1.4292, -2.5210, -0.6276, 2.4066]
CFG = {
    "manual_pick_joints": POSE,
    "manual_pick_speed_scale": 0.3,
    "manual_pick_lift_m": 0.024,
    "grip_open": 0.0,
    "manual_pick_lift_pitch_deg": -22.0,
}


class Arm:
    def __init__(self, q):
        self.q, self.calls, self.last_error = np.asarray(q, float), [], ""

    def not_ready(self):
        return None

    def raw_joints(self):
        return self.q

    def go_to_joint_config(self, joints, label, speed_scale):
        self.calls.append(("go", round(speed_scale, 2)))
        self.q = np.asarray(joints, float)
        return True


def ctx():
    return SimpleNamespace(progress=lambda *a, **k: None, checkpoint=lambda: None)


@pytest.fixture
def fakes(monkeypatch):
    calls = []
    monkeypatch.setattr(mp.take_out, "set_gripper", lambda arm, pos, log, what: arm.calls.append(("open", pos)))
    monkeypatch.setattr(mp.take_out, "close_on_brim", lambda arm, log: arm.calls.append(("close",)) or 0.8)
    monkeypatch.setattr(
        mp.take_out, "move_timed", lambda arm, model, qs, what, speed, state, **k: arm.calls.append(("lift", qs))
    )
    monkeypatch.setattr(
        mp.take_out, "_plan_lift", lambda model, q, cfg: ["lift", cfg["take_lift"], cfg["lift_pitch_deg"]]
    )
    model = SimpleNamespace(fk=lambda q: np.eye(4))
    return calls, model


def test_the_reach_opens_the_gripper_then_moves_there(fakes):
    arm = Arm(np.zeros(7))
    assert mp.pick_ready(arm, CFG, True, ctx(), print)["executed"]
    assert arm.calls == [("open", 0.0), ("go", 0.3)]


def test_already_there_it_only_opens(fakes):
    arm = Arm(POSE)
    mp.pick_ready(arm, CFG, True, ctx(), print)
    assert arm.calls == [("open", 0.0)]


def test_a_dry_run_moves_nothing(fakes):
    arm = Arm(np.zeros(7))
    assert mp.pick_ready(arm, CFG, False, ctx(), print)["executed"] is False
    assert arm.calls == []


def test_bad_joints_refuse_before_anything(fakes):
    arm = Arm(np.zeros(7))
    with pytest.raises(mp.pm.Refused, match="seven joint angles"):
        mp.pick_ready(arm, {**CFG, "manual_pick_joints": [0.0] * 6}, True, ctx(), print)
    assert arm.calls == []


def test_the_close_closes_then_lifts(fakes):
    _, model = fakes
    arm = Arm(POSE)
    out = mp.pick_close(arm, model, CFG, True, ctx(), print)
    assert arm.calls == [("close",), ("lift", ["lift", 0.024, -22.0])]  # the cavity take-out's rise and nose-up turn
    assert out["lift_m"] == 0.024


def test_the_close_tells_the_node_the_hand_holds_it_with_or_without_a_lift(fakes):
    """The node's ctx writes the world state's gripper.holding from this call: with manual_pick_lift_m 0 no lift
    phase follows the close to write it from."""
    _, model = fakes
    for lift in (0.0, 0.024):
        told, c = [], ctx()
        c.hand_closed = lambda told=told: told.append("held")
        mp.pick_close(Arm(POSE), model, {**CFG, "manual_pick_lift_m": lift}, True, c, print)
        assert told == ["held"]


def test_the_close_refuses_off_the_pick_pose(fakes):
    _, model = fakes
    arm = Arm(np.asarray(POSE) + np.radians([0, 0, 0, 10, 0, 0, 0]))
    with pytest.raises(mp.pm.Refused, match="from the microwave pick pose"):
        mp.pick_close(arm, model, CFG, True, ctx(), print)
    assert arm.calls == []  # the gripper never told to close


def test_a_too_high_lift_refuses(fakes):
    _, model = fakes
    with pytest.raises(mp.pm.Refused, match="manual_pick_lift_m"):
        mp.pick_close(Arm(POSE), model, {**CFG, "manual_pick_lift_m": 0.2}, True, ctx(), print)
