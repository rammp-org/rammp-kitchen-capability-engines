"""stream.FilletPath's geometry, stream.min_jerk, and stream.stream_move against a fake arm that
integrates the flange twist it is sent on a fake clock: the tool follows the path and ends at the
goal pose, turned before the last straight stretch, and a far start or a force refuses or stops it."""

import types
from contextlib import contextmanager

import numpy as np
import pytest
import rammp_arm
from scipy.spatial.transform import Rotation

from grab_container import stream

TOOL_Z = 0.134
VIEW = np.array([0.644, -0.117, 0.315])
PRE = np.array([0.648, -0.169, 0.213])
GRASP = np.array([0.747, -0.169, 0.195])


def test_min_jerk_rests_at_both_ends():
    assert stream.min_jerk(0.0) == (0.0, 0.0) and stream.min_jerk(1.0) == (1.0, 0.0)
    assert stream.min_jerk(-1.0) == (0.0, 0.0) and stream.min_jerk(2.0) == (1.0, 0.0)
    s = [stream.min_jerk(x)[0] for x in np.linspace(0, 1, 50)]
    assert np.all(np.diff(s) > 0)


def test_fillet_is_smooth_and_keeps_the_straight_approach():
    path = stream.FilletPath(VIEW, PRE, GRASP, radius=1.0, min_last=0.04)  # a radius too big: shrunk
    assert np.allclose(path.at(0)[0], VIEW) and np.allclose(path.at(path.length)[0], GRASP)
    assert 0 < path.radius < 1.0
    # the last 4 cm at least run straight along the approach
    straight = path.length - path.turn_end
    assert straight >= 0.04 - 1e-9
    assert np.allclose(path.at(path.turn_end + straight / 2)[1], (GRASP - PRE) / np.linalg.norm(GRASP - PRE))
    # continuous position and tangent everywhere, the joins included
    s = np.linspace(0, path.length, 2001)
    pts = np.array([path.at(x)[0] for x in s])
    tans = np.array([path.at(x)[1] for x in s])
    assert np.max(np.linalg.norm(np.diff(pts, axis=0), axis=1)) < 2 * path.length / 2000
    assert np.min(np.sum(tans[1:] * tans[:-1], axis=1)) > 0.999
    # the arc length matches the samples' (the parametrisation is by arc length)
    assert np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)) == pytest.approx(path.length, rel=1e-4)
    # rounding cuts inside the corner: the path never reaches the pre-grasp
    assert np.min(np.linalg.norm(pts - PRE, axis=1)) > 0.01


def test_no_radius_is_the_two_lines():
    path = stream.FilletPath(VIEW, PRE, GRASP, radius=0.0)
    assert path.radius == 0.0
    assert np.allclose(path.at(np.linalg.norm(PRE - VIEW))[0], PRE)
    assert path.length == pytest.approx(np.linalg.norm(PRE - VIEW) + np.linalg.norm(GRASP - PRE))


def test_a_line():
    path = stream.FilletPath(GRASP, None, GRASP + [0, 0, 0.06])
    assert path.length == pytest.approx(0.06) and path.turn_end == 0.0
    assert np.allclose(path.at(0.03)[0], GRASP + [0, 0, 0.03])


class Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


class FakeArm:
    """The flange moves by each twist sent, over one setpoint period. `force(t)`: the measured force."""

    def __init__(self, clock, tool, quat, force=lambda t: np.zeros(3)):
        self.clock, self.force, self.sent, self.closed = clock, force, 0, None
        self.R = Rotation.from_quat(quat)
        self.flange = np.asarray(tool, float) - self.R.apply([0, 0, TOOL_Z])
        self.trace = []

    def get_state(self):
        return {}

    def tool(self):
        return self.flange + self.R.apply([0, 0, TOOL_Z])

    def ee_state(self):
        return types.SimpleNamespace(
            position=self.flange.copy(), orientation=self.R.as_quat(), force=self.force(self.clock.t)
        )

    @contextmanager
    def stream(self, controller):
        assert controller == stream.TWIST_CONTROLLER
        self.closed = False

        def send(v):
            dt = 1.0 / stream.RATE_HZ
            self.flange = self.flange + np.asarray(v[:3]) * dt
            self.R = Rotation.from_rotvec(np.asarray(v[3:]) * dt) * self.R
            self.sent += 1
            self.trace.append((self.tool(), self.R))

        try:
            yield types.SimpleNamespace(send=send)
        finally:
            self.closed = True


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(stream, "time", c)
    monkeypatch.setattr(rammp_arm, "TOOL_Z", TOOL_Z)
    return c


Q_VIEW = Rotation.from_euler("xyz", [0, 40, 20], degrees=True).as_quat()
Q_GRASP = Rotation.from_euler("xyz", [0, 80, 0], degrees=True).as_quat()


def test_unchecked_move_uses_twist_and_turns_before_the_straight(clock):
    path = stream.FilletPath(VIEW, PRE, GRASP, 0.10, 0.04)
    arm = FakeArm(clock, VIEW, Q_VIEW)
    out = stream.stream_move(arm, path, Q_GRASP, 0.02, "approach", lambda s: None)
    assert arm.closed
    assert np.linalg.norm(arm.tool() - GRASP) < stream.END_TOL_M
    assert np.degrees((Rotation.from_quat(Q_GRASP) * arm.R.inv()).magnitude()) < stream.END_TOL_DEG
    assert out["worst_track_m"] < 0.005 and out["worst_track_deg"] < 1.0
    # on the last straight stretch the gripper is already turned to the grasp's orientation
    q2 = path.at(path.turn_end)[0]
    for tool, R in arm.trace:
        if np.linalg.norm(tool - GRASP) < np.linalg.norm(q2 - GRASP) - 0.005:
            assert np.degrees((Rotation.from_quat(Q_GRASP) * R.inv()).magnitude()) < 1.0


def test_stream_move_refuses_a_far_start(clock):
    arm = FakeArm(clock, VIEW + [0.05, 0, 0], Q_VIEW)
    with pytest.raises(stream.Abort, match="from the path's start"):
        stream.stream_move(arm, stream.FilletPath(VIEW, PRE, GRASP, 0.1, 0.04), Q_GRASP, 0.02, "approach", print)
    assert arm.sent == 0 and arm.closed is None  # no session opened


def test_stream_move_refuses_a_long_path(clock):
    far = VIEW + [stream.MAX_PATH_M + 0.01, 0, 0]
    arm = FakeArm(clock, VIEW, Q_VIEW)
    with pytest.raises(stream.Abort, match="path"):
        stream.stream_move(arm, stream.FilletPath(VIEW, None, far), Q_VIEW, 0.02, "x", print)
    assert arm.sent == 0


def test_stream_move_stops_on_force(clock):
    arm = FakeArm(clock, GRASP, Q_GRASP, force=lambda t: np.array([0, 0, 20.0 if t > 1.0 else 0.0]))
    with pytest.raises(stream.Abort, match="force"):
        stream.stream_move(arm, stream.FilletPath(GRASP, None, GRASP + [0, 0, 0.06]), Q_GRASP, 0.015, "raise", print)
    assert arm.closed and arm.tool()[2] < GRASP[2] + 0.06 - 0.005


def test_checked_deviation_matches_arc_fraction_and_wraps_joint_angles():
    t = np.array([0.0, 1.0, 4.0])
    q = np.zeros((3, 7))
    q[:, 0] = np.deg2rad(179.0)
    q[1, 1] = np.deg2rad(35.0)
    reference = stream.JointReference(types.SimpleNamespace(t=t, q=q, qd=np.zeros_like(q)))
    actual = q[1].copy()
    actual[0] = np.deg2rad(-179.0)
    actual[1] += np.deg2rad(4.0)
    reference.velocity(1.0, 4.0, actual)
    reference.velocity(4.0, 4.0, q[-1])
    np.testing.assert_allclose(np.degrees(reference.maximum), [2, 4, 0, 0, 0, 0, 0], atol=1e-10)


@pytest.mark.parametrize("fault", ["joint error", "force"])
def test_checked_joint_stream_stops_and_holds(clock, fault):
    class JointArm(FakeArm):
        def raw_joints(self):
            q = np.zeros(7)
            if fault == "joint error" and self.sent:
                q[3] = np.deg2rad(5.0)
            return q

        @contextmanager
        def stream(self, controller):
            assert controller == stream.JOINT_CONTROLLER

            def send(q):
                np.testing.assert_allclose(q, np.zeros(7))
                self.sent += 1

            try:
                yield types.SimpleNamespace(send=send)
            finally:
                self.closed = True

    arm = JointArm(
        clock,
        GRASP,
        Q_GRASP,
        force=lambda t: np.array([0, 0, 20 if fault == "force" and t > 0 else 0]),
    )
    path = stream.FilletPath(GRASP, None, GRASP + [0, 0, 0.06])
    checked = types.SimpleNamespace(t=np.array([0.0, 1.0]), q=np.zeros((2, 7)), qd=np.zeros((2, 7)))
    lines = []
    with pytest.raises(stream.Abort, match=fault):
        stream.stream_move(arm, path, Q_GRASP, 0.015, "raise", lines.append, checked=checked)
    assert arm.sent == 1 and arm.closed
    assert len(lines) == 1 and lines[0].startswith("raise joint deviation max")
