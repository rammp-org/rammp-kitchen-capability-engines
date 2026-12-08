"""grasp.grab's can target: the hybrid route on a soda can's side -- the fingers rolled 90 deg, the grasp point off the
can's tracked centre (no wrist detection), and a gentle, position-limited close."""

import numpy as np
import pytest
from test_hybrid import Q_PRE, HybridArm
from test_ring import CENTRE, VIEW_POS, FakeCamera, FakeModel, frames

from grab_container import grasp, route_check

CAN = np.array([0.75, -0.10, 0.27])  # a tracked can's centre, arm_mount


class CanArm(HybridArm):
    """The hybrid route's arm with the state reads a can's grab logs (the fingers stop on the can at 0.25)."""

    def __init__(self, closed_at=0.25):
        super().__init__()
        self.closed_at, self.gripper_calls = closed_at, []

    def gripper(self, position, *a, **kw):
        self.gripper_calls.append((position, kw))
        return super().gripper(position, *a, **kw)

    def ee_state(self):
        return type("Ee", (), {"force": [0.0, 0.0, 0.0]})()

    def gripper_state(self):
        return type("G", (), {"position": self.closed_at})()


def grab_can(monkeypatch, arm, yaw=-30.0, route="hybrid"):
    pushed, asked = [], []

    def nearest_pre(model, pre, quat, q_now, **kw):
        asked.append((np.asarray(pre), kw))
        return Q_PRE, 0.5

    monkeypatch.setattr(
        grasp.stream, "stream_move", lambda arm_, path, quat, *a, **kw: pushed.append((path, quat)) or {}
    )
    monkeypatch.setattr(grasp, "nearest_pre", nearest_pre)
    monkeypatch.setattr(route_check, "ToolModel", lambda description: object())
    cam = FakeCamera(frames([CENTRE] * grasp.N_FRAMES))
    out = grasp.grab(
        arm,
        cam,
        FakeModel(cam),
        True,
        lambda s: None,
        lambda *a, **k: None,
        VIEW_POS,
        route,
        yaw_deg=yaw,
        container=CAN,
        target="can",
    )
    return out, pushed, asked


def test_the_can_is_gripped_at_its_offset_centre_with_the_fingers_rolled(monkeypatch):
    arm = CanArm()
    out, pushed, asked = grab_can(monkeypatch, arm)
    R = grasp.grasp_orientation(-30.0, grasp.CAN_FINGER_ROLL_DEG)
    a_h = R[:2, 2] / np.linalg.norm(R[:2, 2])
    left = np.array([-a_h[1], a_h[0], 0.0])
    expected = CAN + grasp.CAN_DEPTH_M * R[:, 2] + grasp.CAN_LATERAL_M * left
    assert np.allclose(out["grasp_point"], expected) and out["target"] == "can" and out["ring"] is None
    brim = grasp.grasp_orientation(-30.0)
    assert np.allclose(R[:, 2], brim[:, 2])  # the same approach ...
    assert np.isclose(abs(brim[:, 0] @ R[:, 1]), 1.0)  # ... the fingers turned 90 deg about it
    assert asked[0][1] == {"free_j7": True}  # J7 rolls that 90 deg from the view, uncounted
    (push, _), (lift, _) = pushed
    assert np.allclose(push.p1, expected) and np.allclose(lift.p1 - lift.p0, [0, 0, grasp.HYBRID_RAISE_M])


def test_the_can_opens_fully_and_closes_slowly_at_the_least_force_to_a_limit(monkeypatch):
    arm = CanArm()
    out, _, _ = grab_can(monkeypatch, arm)
    (open_pos, _), (close_pos, close_kw) = arm.gripper_calls
    assert open_pos == grasp.CAN_GRIP_OPEN
    assert close_pos == grasp.CAN_GRIP_CLOSE
    assert (close_kw["force"], close_kw["speed"]) == (grasp.CAN_GRIP_FORCE, grasp.CAN_GRIP_SPEED)
    assert out["gripper_closed_at"] == 0.25 and out["can_force_change_n"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("closed_at, says", [(0.25, "stopped on it"), (grasp.CAN_GRIP_CLOSE, "reached their limit")])
def test_the_close_is_reported(monkeypatch, closed_at, says):
    logs = []
    arm = CanArm(closed_at)
    monkeypatch.setattr(grasp.stream, "stream_move", lambda *a, **kw: {})
    monkeypatch.setattr(grasp, "nearest_pre", lambda *a, **kw: (Q_PRE, 0.5))
    monkeypatch.setattr(route_check, "ToolModel", lambda description: object())
    cam = FakeCamera(frames([CENTRE] * grasp.N_FRAMES))
    grasp.grab(
        arm,
        cam,
        FakeModel(cam),
        True,
        logs.append,
        lambda *a, **k: None,
        VIEW_POS,
        "hybrid",
        container=CAN,
        target="can",
    )
    assert any(says in line for line in logs)


def test_a_can_takes_only_the_hybrid_route_and_needs_a_position(monkeypatch):
    with pytest.raises(grasp.Abort, match="a can takes the hybrid route"):
        grab_can(monkeypatch, CanArm(), route="streamed")
    cam = FakeCamera(frames([CENTRE] * grasp.N_FRAMES))
    with pytest.raises(grasp.Abort, match="no position"):
        grasp.grab(
            CanArm(),
            cam,
            FakeModel(cam),
            True,
            lambda s: None,
            lambda *a, **k: None,
            VIEW_POS,
            "hybrid",
            container=None,
            target="can",
        )
