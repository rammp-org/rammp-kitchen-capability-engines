"""The look's aim taken while the arm flies (owner 2026-12-07: "create ... 24"; perception/button_aim THE AIM WHILE
THE ARM FLIES, tasks/reach_press THE AIM WITHOUT A STOP FOR IT): synthetic frames along a moving look, each placed by
the arm's joints at its own stamp; the aim taken only where it proves itself, else the standing aim as before; the
node's aim_moving "off" (the default), "shadow" and "on"."""

import math
from collections import Counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from test_button_aim import BUTTON_XY, FLAT_TABLE_Z, OAK_K, PINK, _h0, reach_out_pose, render

from box_opening.models.container import ContainerModel
from box_opening.perception import button_aim, depth_source
from box_opening.perception.button_aim import (
    MOVING_AGREE_M,
    MOVING_HITS,
    MOVING_SPEED_MAX_MPS,
    ButtonAimer,
    MovingAimer,
    MovingFix,
    MovingHit,
    joints_at,
    pose_from_joints,
)
from box_opening.tasks import reach_press

T_END = 10.0  # the look's end on the driver's clock (s)
FRAME_DT = 0.075  # the wrist OAK's frames, ~13 a second
JOINT_DT = 0.0204  # the driver's /joint_states, 49 Hz


@pytest.fixture(scope="module")
def pink():
    return ContainerModel.load(PINK)


def _st(t):
    sec = int(math.floor(t))
    return SimpleNamespace(sec=sec, nanosec=int(round((t - sec) * 1e9)))


def fk_cam(q):
    """The stand-in arm: joints 1-3 the lens, 4-6 its rotation vector, 7 unused."""
    return cv2.Rodrigues(np.asarray(q[3:6], float))[0], np.asarray(q[:3], float)


def _q(rot, cam):
    return [*np.asarray(cam, float), *cv2.Rodrigues(np.asarray(rot, float))[0].ravel(), 0.0]


class Look:
    """A look's last stretch: the camera flying in a straight line at `speed` (m/s) along `way` (unit, base) and
    turning at `turn` (rad/s) about base z, to stand at the 39 deg reach-out pose over the pink box's button at
    T_END. `pose(t)` the camera then; `samples` the driver's readings of the stand-in arm, `JOINT_DT` apart."""

    def __init__(self, m, speed=0.03, turn=0.01, way=(-0.6, -0.2, 0.77)):
        self.b = np.r_[BUTTON_XY, _h0(m)]
        self.cam_end, self.rot_end = reach_out_pose(self.b, 39, 0.295)
        self.way = np.asarray(way, float) / np.linalg.norm(way)
        self.speed, self.turn = float(speed), float(turn)
        ts = np.arange(T_END - 1.0, T_END + 0.3, JOINT_DT)
        self.samples = [SimpleNamespace(t=float(t), stamp=float(t), q=_q(*self.pose(t)), qd=None) for t in ts]

    def pose(self, t):
        left = max(0.0, T_END - float(t))  # standing from T_END on
        rz = cv2.Rodrigues(np.array([0.0, 0.0, self.turn * left]))[0]
        return rz @ self.rot_end, self.cam_end + self.way * self.speed * left


_RENDERS = {}


def frame(m, look, t, shift=(0.0, 0.0)):
    """(colour, depth) of the pink box (its button `shift` m off BUTTON_XY) from where `look` has the camera at t."""
    key = (look.speed, look.turn, round(t, 4), shift)
    if key not in _RENDERS:
        rot, cam = look.pose(t)
        xy = (BUTTON_XY[0] + shift[0], BUTTON_XY[1] + shift[1])
        lid_z = _h0(m)
        _RENDERS[key] = render(cam, rot, [(xy, lid_z, 0.0)], lid_z - 0.12)
    return _RENDERS[key]


def grabber():
    return SimpleNamespace(color=None, depth=None, k=OAK_K, dist=None, color_stamp=None, stamp_offset_s=0.0)


def moving_aimer(m, look, samples=None):
    g = grabber()
    kept = look.samples if samples is None else samples

    def pose_at(t):
        return pose_from_joints(kept, t, fk_cam)

    return g, MovingAimer(g, m, FLAT_TABLE_Z, pose_at, lid_z=_h0(m), prior_xy=BUTTON_XY)


def show(g, m, look, t, stamp=None, shift=(0.0, 0.0)):
    g.color, g.depth = frame(m, look, t, shift)
    g.color_stamp = _st(t if stamp is None else stamp)


def standing_aim(m, look, monkeypatch):
    """The look pose's own aim as the run makes it (ButtonAimer, two agreeing hits) on the still frame at T_END."""
    rot, cam = look.pose(T_END)
    monkeypatch.setattr(depth_source, "camera_pose_at", lambda g, offset_s=None, stamp=None: (rot, cam))
    g = grabber()
    g.color, g.depth = frame(m, look, T_END)
    aimer = ButtonAimer(g, m, FLAT_TABLE_Z, lid_z=_h0(m), prior_xy=BUTTON_XY, min_hits=2)
    for i in (1, 2):
        g.color_stamp = _st(100.0 + i)
        aimer.tick()
    return aimer.fix(measured=True)


# --- the joints at a frame's stamp ---------------------------------------------------------------------------------


def test_the_joints_at_a_stamp_are_the_readings_either_side_interpolated_never_the_newest():
    s = [
        SimpleNamespace(t=0.0, stamp=1.00, q=[0.0, 3.1]),
        SimpleNamespace(t=0.0, stamp=1.02, q=[0.2, -3.1]),
    ]
    q, pair, why, wait = joints_at(s, 1.005)
    assert why is None and pair == (s[0], s[1])
    assert q[0] == pytest.approx(0.05) and q[1] == pytest.approx(3.1 + 0.25 * (2 * math.pi - 6.2))  # the short way
    q, _pair, why, wait = joints_at(s, 1.03)  # past the newest reading: asked again once the next lands
    assert q is None and wait and "after its stamp" in why
    q, _pair, why, wait = joints_at(s, 0.99)
    assert q is None and not wait and "older" in why
    gap = [s[0], SimpleNamespace(t=0.0, stamp=1.08, q=[0.2, 3.1])]
    q, _pair, why, wait = joints_at(gap, 1.04)
    assert q is None and not wait and "80 ms apart" in why
    unstamped = [SimpleNamespace(t=1.0, stamp=0.0, q=[0.0, 0.0])] * 3  # heard, not measured: no stamp to go by
    assert joints_at(unstamped, 1.0)[0] is None


def test_the_cameras_pose_and_speed_come_from_the_joints_at_its_stamp(pink):
    look = Look(pink, speed=0.03, turn=0.01)
    t = T_END - 0.31
    cam, (v, w), why, _wait = pose_from_joints(look.samples, t, fk_cam)
    rot, trans = look.pose(t)
    assert why is None
    assert np.linalg.norm(cam[1] - trans) < 1e-4 and np.allclose(cam[0], rot, atol=1e-4)
    assert v == pytest.approx(0.03, rel=0.01) and w == pytest.approx(0.01, rel=0.02)


# --- the moving aim on synthetic frames along a moving look ----------------------------------------------------------


def test_along_a_moving_look_the_aim_is_found_and_is_the_standing_one(pink, monkeypatch):
    """The camera flying the look's last stretch at 30 mm/s and turning 0.01 rad/s, a frame every 75 ms placed by the
    joints at its stamp: three frames make the fix (each from a pose of its own, the camera under the bound at the
    button), and it is the look pose's standing aim within a millimetre, the button within 2 mm."""
    look = Look(pink)
    g, aimer = moving_aimer(pink, look)
    got = []
    for k in (2, 1, 0):
        show(g, pink, look, T_END - k * FRAME_DT)
        got.append(aimer.tick())
    assert got == [False, False, True], (aimer.why_not(), aimer.rejects)
    fx = aimer.fix()
    assert isinstance(fx, MovingFix) and fx.hits == [0, 1, 2]
    assert all(h.kept and h.speed_mps < MOVING_SPEED_MAX_MPS for h in aimer.hits)
    standing = standing_aim(pink, look, monkeypatch)
    assert standing is not None
    assert math.hypot(fx.measured[0] - standing[0], fx.measured[1] - standing[1]) < 0.001
    assert fx.measured[2] == pytest.approx(standing[2], abs=0.002)
    assert math.hypot(fx.measured[0] - look.b[0], fx.measured[1] - look.b[1]) < 0.002
    assert abs(fx.above_m) < 0.003 and fx.lid_z == pytest.approx(look.b[2], abs=0.003)


def test_a_frame_whose_joints_are_not_heard_yet_is_judged_once_they_are(pink):
    look = Look(pink)
    early = [s for s in look.samples if s.stamp < T_END - 2 * FRAME_DT]  # the readings after its stamp not in yet
    g, aimer = moving_aimer(pink, look, samples=early)
    show(g, pink, look, T_END - 2 * FRAME_DT)
    assert not aimer.tick() and aimer.frames == 0 and "after its stamp" in aimer.last_why
    early[:] = look.samples  # ... they land
    aimer.tick()
    assert aimer.frames == 1 and len(aimer.hits) == 1


def test_a_stamp_the_joints_cannot_place_gives_no_aim(pink):
    """A stamp error: the driver's readings either side of one frame's stamp 80 ms apart (dropped). That frame is
    refused, two hits are not three: no aim in flight, the standing aim decides."""
    look = Look(pink)
    t_mid = T_END - FRAME_DT
    gap = [s for s in look.samples if not t_mid - 0.04 < s.stamp < t_mid + 0.04]
    g, aimer = moving_aimer(pink, look, samples=gap)
    for k in (2, 1, 0):
        show(g, pink, look, T_END - k * FRAME_DT)
        assert not aimer.tick()
    assert aimer.fix() is None and len(aimer.hits) == 2
    assert "apart" in " ".join(aimer.rejects)
    assert "2 hits under 50 mm/s" in aimer.why_not()


def test_frames_stamped_off_their_pixels_on_a_faster_look_give_no_aim(pink):
    """The camera at 120 mm/s at the button: a frame's stamp may be 30 ms off its pixels, 3.6 mm there. Every hit
    is found and none is kept: no aim in flight."""
    look = Look(pink, speed=0.12, turn=0.0)
    g, aimer = moving_aimer(pink, look)
    for k in (2, 1, 0):
        show(g, pink, look, T_END - 0.2 - k * FRAME_DT)
        assert not aimer.tick()
    assert len(aimer.hits) == 3 and not any(h.kept for h in aimer.hits)
    assert all(h.speed_mps == pytest.approx(0.12, rel=0.02) for h in aimer.hits)
    assert aimer.fix() is None and "0 hits under 50 mm/s" in aimer.why_not()


def test_a_hit_that_disagrees_is_left_out_and_three_that_agree_are_needed(pink):
    """One frame's button 6 mm off the others' (a hit that disagrees): with it, three hits are no fix; a fourth that
    agrees makes one, of the three that agree."""
    look = Look(pink)
    g, aimer = moving_aimer(pink, look)
    for k, shift in ((3, (0.0, 0.0)), (2, (0.006, 0.0)), (1, (0.0, 0.0))):
        show(g, pink, look, T_END - k * FRAME_DT, shift=shift)
        assert not aimer.tick()
    assert len(aimer.hits) == 3 and aimer.fix() is None
    assert "agree within 3 mm" in aimer.why_not()
    show(g, pink, look, T_END)
    assert aimer.tick()
    assert aimer.fix().hits == [0, 2, 3]


def test_three_hits_from_one_pose_are_one_look(pink):
    """The arm standing: three frames from one pose agree, and prove nothing of the placement: no fix."""
    look = Look(pink)
    g, aimer = moving_aimer(pink, look)
    for k in range(3):
        show(g, pink, look, T_END + 0.05 + k * FRAME_DT)
        assert not aimer.tick()
    assert sum(h.kept for h in aimer.hits) == 3 and aimer.fix() is None


# --- hosted on the look: the frames while it flies ------------------------------------------------------------------


class FakeClient:
    def __init__(self, ends_after):
        self.last_execution = {"progress": 0.0, "sent_at": 0.0}
        self._abort = SimpleNamespace(requested=False)
        self.ends_after = ends_after
        self.spins = 0


def test_the_frames_are_taken_while_the_look_flies_and_stop_once_it_proves_itself(pink, monkeypatch):
    """fly_moving_aim spins the node (each spin here lands the next frame) until the aim proves itself: three frames,
    the look still flying."""
    from box_opening.tasks import press_demo

    look = Look(pink)
    g, aimer = moving_aimer(pink, look)
    client = FakeClient(ends_after=10)
    client.last_execution["sent_at"] = reach_press.time.monotonic()
    times = [T_END - k * FRAME_DT for k in (4, 3, 2, 1, 0)]

    def spin(node):
        client.spins += 1
        if client.spins <= len(times):
            show(g, pink, look, times[client.spins - 1])
        if client.spins >= client.ends_after:
            client.last_execution["progress"] = 1.0

    monkeypatch.setattr(press_demo, "_spin_detect", spin)
    moving = reach_press.MovingLook("on", aimer=aimer)
    reach_press.fly_moving_aim(None, client, moving, flight_s=1.5)
    assert client.spins == 3 and moving.fix() is not None
    assert moving.past_end_s is None and moving.left_s == pytest.approx(1.5, abs=0.2)


def test_the_frames_stop_at_the_looks_end_and_its_tail_and_on_an_abort(pink, monkeypatch):
    from box_opening.tasks import press_demo

    aimer = SimpleNamespace(frames=0, tick=lambda: False)
    client = FakeClient(ends_after=4)
    client.last_execution["sent_at"] = reach_press.time.monotonic()

    def spin(node):
        client.spins += 1
        if client.spins >= client.ends_after:
            client.last_execution["progress"] = 1.0

    monkeypatch.setattr(press_demo, "_spin_detect", spin)
    moving = reach_press.MovingLook("shadow", aimer=aimer)
    reach_press.fly_moving_aim(None, client, moving, flight_s=1.5)
    assert (
        client.spins >= 4 and reach_press.AIM_MOVING_TAIL_S <= moving.past_end_s < reach_press.AIM_MOVING_TAIL_S + 0.1
    )
    client = FakeClient(ends_after=10**6)
    client._abort.requested = True
    reach_press.fly_moving_aim(None, client, reach_press.MovingLook("on", aimer=aimer), flight_s=1.5)
    assert client.spins == 0


# --- the switch: shadow (the default), on, off ----------------------------------------------------------------------


def test_aim_moving_is_off_unless_it_says_on_or_shadow():
    """(review of #139, 2026-12-08: unset or mistyped is the node's own default, "off", not shadow)"""
    from box_opening.constants import AIM_MOVING_ENV

    assert reach_press.aim_moving_mode({}) == "off"
    assert reach_press.aim_moving_mode({AIM_MOVING_ENV: " ON "}) == "on"
    assert reach_press.aim_moving_mode({AIM_MOVING_ENV: "shadow"}) == "shadow"
    assert reach_press.aim_moving_mode({AIM_MOVING_ENV: "yes"}) == "off"


class Notes:
    def __init__(self):
        self.rows = []

    def note(self, kind, **fields):
        self.rows.append((kind, fields))

    def kinds(self):
        return [k for k, _f in self.rows]

    def row(self, kind):
        return next(f for k, f in self.rows if k == kind)


PRIOR = (0.84, 0.12, 0.421)
STANDING = ((0.851, 0.121, 0.425), 0.0)  # (the press point moved out, yaw)
STANDING_MEASURED = (0.840, 0.120, 0.421)


def proven(xyz=(0.8412, 0.1203, 0.4213), lid_z=0.4212):
    """A MovingLook whose aim proved itself on three hits at `xyz`."""
    hits = [
        MovingHit(
            xyz=xyz,
            above=0.0005,
            lid_z=lid_z,
            table=(float("nan"), float("nan")),
            cam=(np.eye(3), np.zeros(3)),
            t=T_END - k * FRAME_DT,
            speed_mps=0.02,
            kept=True,
            sighting=SimpleNamespace(uv=(320.0, 200.0), r_px=27.0, diameter_m=0.044),
            frame=SimpleNamespace(),
        )
        for k in (2, 1, 0)
    ]
    fx = MovingFix(
        xyz=xyz,
        measured=xyz,
        above_m=0.0005,
        lid_z=lid_z,
        table_off=float("nan"),
        table_raw=float("nan"),
        hits=[0, 1, 2],
    )
    aimer = SimpleNamespace(hits=hits, frames=3, rejects=Counter(), fix=lambda: fx, why_not=lambda: None)
    return reach_press.MovingLook("on", aimer=aimer, t0=0.0)


@pytest.fixture
def standing(monkeypatch):
    """The standing aim (reach_press._aim) stood in for: its calls, and the aim it makes."""
    from box_opening.tasks import press_demo

    calls = []

    def aim(node, watcher, yaw, lid_z, prior_xy, runner, tag, **kw):
        calls.append((lid_z, tuple(prior_xy), tag, kw))
        return STANDING, "2 of 2 hits agree", 0.4, STANDING_MEASURED

    monkeypatch.setattr(reach_press, "_aim", aim)
    monkeypatch.setattr(press_demo, "save_aim_frame", lambda *a, **k: None)
    return calls


def test_on_an_aim_that_proved_itself_decides_and_the_arm_does_not_stand_for_one(standing):
    moving = proven()
    runner, watcher = Notes(), SimpleNamespace(grab=None)
    got, status, up_mm, measured = reach_press.look_aim(None, watcher, 0.0, PRIOR, runner, 0.4215, moving)
    assert standing == []  # no standing aim
    assert got[0] == pytest.approx(reach_press.aim_forward((0.8412, 0.1203, 0.4213)))
    assert measured == pytest.approx((0.8412, 0.1203, 0.4213)) and up_mm == pytest.approx(0.5)
    assert "taken while the look flew" in status
    assert runner.kinds() == ["reach-aim", "aim_moving"]
    assert runner.row("reach-aim")["moving"] is True and runner.row("aim_moving")["used"] is True
    assert watcher.last_aim == pytest.approx((0.8412, 0.1203, 0.4213)) and watcher.last_aim_frame[0] == "reach-aim"


def test_on_an_aim_that_did_not_prove_itself_is_the_standing_aim_as_before(standing):
    moving = reach_press.MovingLook(
        "on",
        aimer=SimpleNamespace(
            hits=[], frames=4, rejects=Counter(), fix=lambda: None, why_not=lambda: "2 hits under 50 mm/s"
        ),
        t0=0.0,
    )
    runner = Notes()
    got = reach_press.look_aim(None, SimpleNamespace(), 0.0, PRIOR, runner, None, moving)
    assert got == (STANDING, "2 of 2 hits agree", 0.4, STANDING_MEASURED)
    assert standing == [(PRIOR[2], PRIOR[:2], "reach-aim", {})]  # as before: the find's top, no look frame
    row = runner.row("aim_moving")
    assert row["used"] is False and row["proven"] is False and "2 hits under" in row["why"]


def test_on_an_aim_whose_lid_is_not_the_look_frames_is_the_standing_aim(standing):
    """The look's own frame has the lid 40 mm over where the aim in flight read it (lid_under_look): the standing
    aim, judged by that frame's top, as before."""
    runner = Notes()
    got = reach_press.look_aim(None, SimpleNamespace(), 0.0, PRIOR, runner, 0.4612, proven())
    assert got[0] == STANDING
    assert standing == [(0.4612, PRIOR[:2], "reach-aim", {"lid_by_view": True})]
    assert runner.row("aim_moving")["used"] is False and "look frame's top" in runner.row("aim_moving")["why"]


def test_shadow_records_both_and_the_standing_aim_decides(standing):
    moving = proven()
    moving.mode = "shadow"
    runner = Notes()
    got = reach_press.look_aim(None, SimpleNamespace(), 0.0, PRIOR, runner, None, moving)
    assert got == (STANDING, "2 of 2 hits agree", 0.4, STANDING_MEASURED)
    assert len(standing) == 1
    row = runner.row("aim_moving")
    assert row["mode"] == "shadow" and row["proven"] is True and row["used"] is False
    assert row["standing"] == list(STANDING_MEASURED) and row["measured"] == [0.8412, 0.1203, 0.4213]
    assert row["apart_mm"] == pytest.approx(1000 * math.hypot(0.0012, 0.0003), abs=0.1)
    assert row["dz_mm"] == pytest.approx(0.3, abs=0.05) and row["hit_apart_mm"] == [1.2, 1.2, 1.2]
    assert "reach-aim" not in runner.kinds()  # (the standing aim's own row is _aim's)


def test_off_is_today(standing, monkeypatch):
    """ "off": no aim in flight is made (moving_look None, nothing hosted on the look) and the standing aim is asked
    exactly as before, with no row of the aim in flight."""
    assert reach_press.moving_look(None, SimpleNamespace(grab=object()), None, PRIOR, mode="off") is None
    runner = Notes()
    got = reach_press.look_aim(None, SimpleNamespace(), 0.0, PRIOR, runner, 0.4215, None)
    assert got[0] == STANDING
    assert standing == [(0.4215, PRIOR[:2], "reach-aim", {"lid_by_view": True})]
    assert runner.rows == []


def test_no_lens_read_at_rest_is_no_aim_in_flight():
    ctx = SimpleNamespace(model=None, client=None)
    moving = reach_press.moving_look(ctx, SimpleNamespace(grab=object(), table_z=0.3), None, PRIOR, mode="shadow")
    assert moving.aimer is None and moving.fix() is None and moving.why_not() == "no lens in the hand read at rest"


def test_the_agreement_is_the_stricter_of_the_two_tolerances():
    from box_opening.tasks import depth_press

    assert MOVING_HITS == 3
    assert MOVING_AGREE_M == min(depth_press.LOOK_AGREE_M, button_aim.AGREE_M)
    assert MOVING_SPEED_MAX_MPS == pytest.approx(0.05)
