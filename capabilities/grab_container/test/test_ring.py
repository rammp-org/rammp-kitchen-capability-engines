"""grasp.ring_in_frame and grasp.detect_ring on a brim rendered from the wrist camera's view pose: the
fitted outer edge lands on the true one, and the checks reject a wrong-sized ring, a ring cut off by
the image's edge, too few frames and frames that disagree. grasp.grab hands `motion` to every move."""

import time
import types

import numpy as np
import pytest
from capability_engine.arm import HOLD_FIXED, Plan
from scipy.spatial.transform import Rotation

from grab_container import grasp

W, H = 640, 400
K = (398.4, 398.3, 338.0, 203.2)
CENTRE, HEIGHT = np.array([0.98, -0.01]), 0.266


def view(c=CENTRE, back=0.15, up=0.25):
    """The camera (R, t) in the base frame VIEW_BACK_M back and VIEW_UP_M above the brim, looking at it."""
    t = np.array([c[0] - back, c[1], HEIGHT + up])
    z = np.array([*c, HEIGHT]) - t
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z]), t


def render(R, t, c=CENTRE, r_out=grasp.RING_RADIUS_M, r_in=0.07, gap_deg=(100, 115), noise=0.003, seed=0):
    """The brim's mask (a flat annulus, broken over `gap_deg`, as YOLO's masks often are) and a depth
    image of it in metres (plane depth + noise; 0 off the brim)."""
    fx, fy, cx, cy = K
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], axis=-1) @ R.T
    s = (HEIGHT - t[2]) / rays[..., 2]
    p = t + s[..., None] * rays
    d = p[..., :2] - c
    rad, ang = np.linalg.norm(d, axis=-1), np.degrees(np.arctan2(d[..., 1], d[..., 0])) % 360
    m = (s > 0) & (rad >= r_in) & (rad <= r_out) & ~((ang >= gap_deg[0]) & (ang <= gap_deg[1]))
    dm = np.where(m, s + np.random.default_rng(seed).normal(0, noise, s.shape), 0.0).astype(np.float32)
    return m, dm


def test_fit_finds_the_outer_edge():
    R, t = view()
    m, dm = render(R, t)
    c, r, h, rms = grasp.ring_in_frame(m, dm, K, R, t)
    assert np.linalg.norm(c - CENTRE) < 1e-3
    assert abs(r - grasp.RING_RADIUS_M) < 1e-3
    assert abs(h - HEIGHT) < 1e-3
    assert rms < 1e-3


def test_wrong_size_is_rejected():
    R, t = view()
    m, dm = render(R, t, r_out=grasp.RING_RADIUS_M - 0.01, r_in=0.06)
    assert grasp.ring_in_frame(m, dm, K, R, t).startswith("radius")


def test_ring_cut_by_the_image_edge_is_rejected():
    R, t = view(back=0.02, up=0.12)  # so close that the brim runs off the image
    m, dm = render(R, t)
    assert m[:, 0].any() or m[:, -1].any() or m[0].any() or m[-1].any()
    assert isinstance(grasp.ring_in_frame(m, dm, K, R, t), str)


class FakeCamera:
    """Camera's interface for detect_ring, serving one rendered frame per new stamp."""

    def __init__(self, frames):
        self.frames, self.i, self.stamp = frames, 0, None

    def frame(self, timeout, after=None):
        if self.i >= len(self.frames):
            time.sleep(timeout)  # as Camera.frame: no new frame within the timeout
            return None
        self.R, self.t, m, dm = self.frames[self.i]
        self.i += 1
        self.stamp, self.mask = self.i, m
        return np.zeros((H, W, 3), np.uint8), dm

    def intrinsics(self):
        return K

    def pose_in_base(self, stamp=None):
        return self.R, self.t


class FakeModel:
    """YOLO's predict() result shape: one grabber mask (the camera's current one) at conf 0.9."""

    def __init__(self, camera):
        self.camera = camera

    def predict(self, bgr, **kw):
        m = self.camera.mask.astype(np.float32)
        cpu = types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: m))
        boxes = types.SimpleNamespace(cls=types.SimpleNamespace(tolist=lambda: [0.0]), conf=[0.9])
        return [types.SimpleNamespace(masks=types.SimpleNamespace(data=[cpu]), boxes=boxes, names={0: "grabber"})]


def frames(centres):
    out = []
    for i, c in enumerate(centres):
        R, t = view()
        out.append((R, t, *render(R, t, c=np.asarray(c), seed=i)))
    return out


@pytest.mark.parametrize("yaw", [0.0, 30.0])
def test_detect_ring_returns_the_edge_facing_the_approach(yaw):
    cam = FakeCamera(frames([CENTRE] * grasp.N_FRAMES))
    edge, ring = grasp.detect_ring(cam, FakeModel(cam), yaw)
    a = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])  # the approach, horizontal
    assert np.allclose(grasp.grasp_orientation(yaw)[:2, 2] / np.linalg.norm(grasp.grasp_orientation(yaw)[:2, 2]), a)
    assert np.linalg.norm(edge - [*(CENTRE - grasp.RING_RADIUS_M * a), HEIGHT]) < 1e-3
    assert ring["spread_m"] < 1e-3 and ring["conf"] == 0.9


def test_approach_yaw_is_round_the_brim_from_the_base(monkeypatch):
    monkeypatch.setattr(grasp, "GRASP_AROUND_DEG", 30.0)
    c = np.array([0.79, -0.14])  # 10 deg clockwise of +x
    assert grasp.approach_yaw(c) == pytest.approx(np.degrees(np.arctan2(-0.14, 0.79)) + 30.0)
    # the grasp point is 30 deg counter-clockwise (from above) round the brim from the base-facing one
    edge = c - grasp.RING_RADIUS_M * np.array(
        [np.cos(np.radians(grasp.approach_yaw(c))), np.sin(np.radians(grasp.approach_yaw(c)))]
    )
    nearest = c - grasp.RING_RADIUS_M * c / np.linalg.norm(c)
    u, v = nearest - c, edge - c
    assert np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)) == pytest.approx(30.0)


def test_detect_ring_refuses_too_few_frames(monkeypatch):
    monkeypatch.setattr(grasp, "DETECT_TIMEOUT_S", 0.6)
    cam = FakeCamera(frames([CENTRE] * (grasp.N_FRAMES - 1)))
    with pytest.raises(grasp.Abort, match="not seen stably"):
        grasp.detect_ring(cam, FakeModel(cam), 0.0)


def test_a_stop_while_waiting_for_frames_is_honoured_within_a_slice():
    """A stalled camera (no new frames): the checkpoint runs every FRAME_WAIT_S, so a cancel ends the wait then,
    not at DETECT_TIMEOUT_S."""

    class Cancelled(Exception):
        pass

    cam = FakeCamera([])
    calls = []

    def checkpoint():
        calls.append(time.monotonic())
        if len(calls) == 2:
            raise Cancelled()

    t0 = time.monotonic()
    with pytest.raises(Cancelled):
        grasp.detect_ring(cam, FakeModel(cam), 0.0, checkpoint)
    assert time.monotonic() - t0 < grasp.FRAME_WAIT_S + 0.3


def test_detect_ring_refuses_frames_that_disagree():
    centres = [CENTRE] * (grasp.N_FRAMES - 1) + [CENTRE + [0.0, 3 * grasp.AGREE_M]]
    cam = FakeCamera(frames(centres))
    with pytest.raises(grasp.Abort, match="disagree"):
        grasp.detect_ring(cam, FakeModel(cam), 0.0)


class FakeArm:
    """self.arm for grasp.grab: records each move's label, waypoints and keyword arguments."""

    last_error = ""

    def __init__(self):
        self.moves, self.grips = [], []

    def not_ready(self):
        return None

    def gripper(self, position, *a, **kw):
        self.grips.append(position)
        return True

    def go_to_ee_poses(self, targets, label, **kw):
        self.moves.append((label, list(targets), kw))
        return True

    def go_to_ee_pose(self, pos, quat, label, **kw):
        self.moves.append((label, quat, kw))
        return True


VIEW_POS = np.array([0.83, -0.01, 0.52])


def test_grab_planned_approaches_in_one_motion_held_fixed_and_raises_level():
    cam, arm = FakeCamera(frames([CENTRE] * grasp.N_FRAMES)), FakeArm()
    motion = {"control_mode": 1, "gains": "medium"}
    out = grasp.grab(
        arm, cam, FakeModel(cam), True, lambda s: None, lambda *a, **k: None, VIEW_POS, "planned", **motion
    )
    assert out["raised"] and out["route"] == "planned"
    assert arm.grips == [grasp.GRIP_OPEN, grasp.GRIP_CLOSE]
    (label, (pre, at), kw), (raise_label, quat, raise_kw) = arm.moves
    assert (label, kw) == ("approach", motion)
    assert pre.speed_scale == at.speed_scale == grasp.APPROACH_SPEED_SCALE
    assert (pre.blend_radius, at.blend_radius) == (grasp.BLEND_M, 0.0)  # cut the pre-grasp corner
    assert (pre.hold, at.hold) == (0, HOLD_FIXED)  # the hold on the pre-grasp -> rim leg only
    back = np.subtract(at.pos, pre.pos)
    assert np.linalg.norm(back) == pytest.approx(grasp.PLANNED_STANDOFF_M)  # on the approach, 6 cm back
    assert (raise_label, raise_kw) == ("raise", motion)
    approach = Rotation.from_quat(quat).as_matrix()[:, 2]
    assert approach[2] == pytest.approx(0.0, abs=1e-9)  # level with the world


def test_grab_streamed_arcs_from_the_view_and_raises_straight(monkeypatch):
    cam, arm = FakeCamera(frames([CENTRE] * grasp.N_FRAMES)), FakeArm()
    streamed = []
    monkeypatch.setattr(grasp, "STREAM_SPEED_SCALE", 2.0)
    monkeypatch.setattr(
        grasp.stream,
        "stream_move",
        lambda arm, path, quat, speed, label, log, rot=None: streamed.append((label, path, quat, speed, rot)) or {},
    )
    out = grasp.grab(arm, cam, FakeModel(cam), True, lambda s: None, lambda *a, **k: None, VIEW_POS, "streamed", 0.05)
    assert out["raised"] and arm.moves == []  # nothing planned after the view
    assert arm.grips == [grasp.GRIP_OPEN, grasp.GRIP_CLOSE]
    (a_label, approach, a_quat, a_speed, a_rot), (r_label, lift, r_quat, r_speed, _) = streamed
    assert (a_label, a_speed, a_rot, r_label, r_speed) == (  # every streamed speed x STREAM_SPEED_SCALE
        "approach",
        2 * grasp.STREAM_APPROACH_SPEED_MPS,
        2 * grasp.stream.ROT_SPEED_RADPS,
        "raise",
        2 * grasp.STREAM_RAISE_SPEED_MPS,
    )
    assert np.allclose(approach.p0, VIEW_POS) and np.allclose(approach.p1, out["grasp_point"])
    assert approach.radius == pytest.approx(0.05)
    assert np.allclose(lift.p1 - lift.p0, [0, 0, grasp.RAISE_M]) and np.allclose(r_quat, a_quat)


def test_grab_streamed_stop_on_the_raise_holds_the_grip(monkeypatch):
    cam, arm = FakeCamera(frames([CENTRE] * grasp.N_FRAMES)), FakeArm()

    def fake(arm, path, quat, speed, label, log, rot=None):
        if label == "raise":
            raise grasp.stream.Abort("raise: force 14.0 N off its start -- stopped, HOLDING HERE")
        return {}

    monkeypatch.setattr(grasp.stream, "stream_move", fake)
    out = grasp.grab(arm, cam, FakeModel(cam), True, lambda s: None, lambda *a, **k: None, VIEW_POS, "streamed")
    assert out["raised"] is False and arm.grips == [grasp.GRIP_OPEN, grasp.GRIP_CLOSE]


def test_grab_streamed_mock_skips_the_streams_and_says_held(monkeypatch):
    """mock: the mock arm doesn't move under a stream, so the streamed moves are skipped; the rest runs."""
    arm, steps = FakeArm(), []

    def no_stream(*a, **k):
        raise AssertionError("a mock grab opened a stream")

    monkeypatch.setattr(grasp.stream, "stream_move", no_stream)
    out = grasp.grab(
        arm,
        None,
        None,
        True,
        lambda s: None,
        lambda *a, **k: None,
        VIEW_POS,
        "streamed",
        mock=True,
        held=lambda: steps.append("held"),
    )
    assert out["raised"] and out["approach_stream"] == {"mock": True} and steps == ["held"]
    assert arm.grips == [grasp.GRIP_OPEN, grasp.GRIP_CLOSE]


def test_grab_refuses_an_unknown_route():
    cam, arm = FakeCamera(frames([CENTRE] * grasp.N_FRAMES)), FakeArm()
    with pytest.raises(grasp.Abort, match="route"):
        grasp.grab(arm, cam, FakeModel(cam), True, lambda s: None, lambda *a, **k: None, VIEW_POS, "teleport")


class PlanArm:
    """plan_to_pose for grasp.view_joints: each call's (pos, start) recorded; plans end at `ends`."""

    def __init__(self, ends):
        self.ends, self.calls = list(ends), []

    def plan_to_pose(self, pos, quat, start, hold=0):
        self.calls.append((np.asarray(pos), list(start)))
        end = self.ends.pop(0)
        if end is None:
            return Plan(False, "IK_FAIL")
        return Plan(True, "ok", np.array([0.0, 1.0]), np.array([list(start), end]))


def test_view_joints_come_from_the_grasp_branch():
    q_grasp, q_view = [0.1] * 7, [0.2] * 7
    arm = PlanArm([q_grasp, q_view])
    c = np.array([0.75, -0.16, 0.2])
    out = grasp.view_joints(arm, VIEW_POS, [0, 0, 0, 1], c, 30.0, [0.0] * 7, lambda s: None)
    assert out == q_view
    (p_grasp, start1), (p_view, start2) = arm.calls
    assert np.allclose(p_grasp, grasp.grasp_targets(c, 30.0)[1]) and start1 == [0.0] * 7
    assert np.allclose(p_view, VIEW_POS) and start2 == q_grasp  # back to the view from the grasp


@pytest.mark.parametrize("ends", [[None], [[0.1] * 7, None]])
def test_view_joints_fall_back_to_the_pose(ends):
    out = grasp.view_joints(PlanArm(ends), VIEW_POS, [0, 0, 0, 1], np.array([0.75, -0.16, 0.2]), 30.0, [0.0] * 7, print)
    assert out is None
