"""The place's rules and its motion on a numerical arm: only right of where it starts (max_left_m), the steady lowering,
the streamed motion's stops, the way home. No hardware. Needs capability_engine's imports (the arm test image)."""

import ast
import contextlib
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("cv2")
for path in ("capabilities/microwave_place", "shared/microwave_common", "capability_engine"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / path))
pytest.importorskip("capability_engine.arm")

import rammp_arm  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from microwave_place import left_wall, microwave_detection, stream  # noqa: E402
from microwave_place import place_motion as pm  # noqa: E402

HAND = Rotation.from_euler("y", 100, degrees=True)  # pointing along +x, 10 deg nose-down
START = np.array([0.60, 0.0, 0.40, 0.0, 0.0, 0.0, 0.0])


class Cancelled(Exception):
    pass


class Gantry:
    """An arm whose first three joints are the tool's position and whose hand never turns."""

    def fk(self, q, link="tool"):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = HAND.as_matrix(), np.asarray(q, dtype=float)[:3]
        return T

    def ik(self, pos, quat, seed, **kwargs):
        return np.r_[pos, np.asarray(seed, dtype=float)[3:]]


def oven_at(yaw_deg=0.0, centre=(1.0, 0.0, 0.2)):
    yaw = np.radians(yaw_deg)
    n, w = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    b, half, up = np.asarray(centre), w * microwave_detection.OPENING[0] / 2, np.array([0, 0, 0.1905])
    return pm.Oven(
        dict(
            insertion_axis=n,
            lateral_axis_left=w,
            opening_corners=[b - half, b + half, b + half + up, b - half + up],
            point=b + 0.15 * n + [0, 0, 0.016],
            floor_z=b[2] + 0.016,
        )
    )


# -- only right of where it starts ---------------------------------------------------------------------------------


@pytest.mark.parametrize("yaw_deg", [0.0, -20.0])
@pytest.mark.parametrize("left", [0.07, 0.021])
def test_a_spot_left_of_the_hand_is_reached_straight_in_from_at_most_max_left(yaw_deg, left):
    oven, model = oven_at(yaw_deg), Gantry()
    target = START[:3] + 0.3 * oven.n + left * oven.w
    cand = dict(heading=oven.n, quat=HAND.as_quat(), target=target, insert_m=0.25, pre=target - 0.25 * oven.n)
    quat = Rotation.from_euler("z", yaw_deg, degrees=True) * HAND  # the hand along the oven's axis
    model.fk = lambda q, link="tool": _pose(quat, q)
    cand["quat"] = quat.as_quat()
    moved, computed = pm.straight_in(model, START, oven, cand, 0.02)
    assert computed == pytest.approx(left)
    assert (moved["target"] - START[:3]) @ oven.w == pytest.approx(0.02)  # no further left than that ...
    assert (moved["target"] - cand["target"]) @ oven.n == pytest.approx(0.0)  # ... as far in as before
    np.testing.assert_allclose(moved["target"] - moved["pre"], 0.25 * oven.n)  # ... along the oven's axis


def _pose(R, q):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.as_matrix(), np.asarray(q, dtype=float)[:3]
    return T


@pytest.mark.parametrize("left", [0.02, 0.0, -0.15])
def test_a_spot_right_of_the_hand_or_within_max_left_is_left_alone(left):
    oven = oven_at()
    target = START[:3] + [0.3, left, 0.0]
    cand = dict(heading=oven.n, quat=HAND.as_quat(), target=target, insert_m=0.25, pre=target - 0.25 * oven.n)
    same, computed = pm.straight_in(Gantry(), START, oven, cand, 0.02)
    assert same is cand and computed == pytest.approx(left)


def test_the_walls_stand_max_left_past_what_the_arm_has_there_at_the_start(monkeypatch):
    """Each wall clears the start by clear_min + max_left; none is let further left than the container (or the door's
    hinge) just because the forearm, further out, is."""
    oven, at = oven_at(), {}

    def left_edge(model, held, q, oven, zone, arm=True, checkpoint=None):
        if not arm:
            return 0.06, "the container"
        edge = 0.30 if zone[0] == left_wall.REACH_S else 0.02  # the elbow behind; the wrist beside the door
        return at.setdefault(zone, edge), "link"

    monkeypatch.setattr(left_wall, "left_edge", left_edge)
    boxes, info = left_wall.walls(None, None, START, oven, microwave_detection.RECESS, 0.005, 0.02)
    assert [b["name"] for b in boxes] == ["left_of_start_behind"] + [f"left_of_start_door_{k}" for k in range(6)]
    for box in boxes:
        right_face = oven.to_oven([box["position"]])[0, 0] - box["dims"][1] / 2
        edge = 0.30 if box["name"].endswith("behind") else 0.06
        assert right_face == pytest.approx(edge + 0.02 + 0.005 + left_wall.GAP)
    assert info["door_0"]["of"] == "the container"


def wall_hit(target_left, max_left=0.02, radius=0.0843):
    """check_carried for a line in `target_left` of the start, against a wall max_left past the container there."""
    face = radius + max_left + 0.005 + left_wall.GAP

    def clearance(T, bodies):
        return min((face - (T[1, 3] + radius), f"the container vs {name}") for _, name in bodies)

    cand = dict(
        target=np.array([0.9, target_left, 0.4]), heading=np.array([1.0, 0, 0]), quat=HAND.as_quat(), insert_m=0.3
    )
    checker = SimpleNamespace(bodies=[(1, "left_of_start_door_2")])
    pm.check_carried(checker, SimpleNamespace(clearance=clearance), cand, 0.005)


def test_a_way_in_through_the_wall_is_refused_and_said_in_words():
    wall_hit(0.02)  # max_left_m itself passes
    with pytest.raises(pm.StageFailed, match="left_of_start_door_2") as error:
        wall_hit(0.03)
    attempts = [dict(stage="route", reason=str(error.value))] * 4
    said = pm.refusal(attempts, {}, oven_at(), 5.0)
    assert "goes left of where the arm starts, and it only moves right" in said and "4 of 4 tries" in said


# -- the lowering, and the one motion -------------------------------------------------------------------------------


def tool_speed(path, T, n=4000):
    t = np.linspace(0.0, T, n)
    p = np.array([path(x)[:3] for x in t])
    return np.diff(p, axis=0) / np.diff(t)[:, None]


@pytest.mark.parametrize("depth", [0.02, 0.06])
def test_the_lowering_is_never_faster_than_lowering_speed(depth):
    down = [START - [0, 0, z, 0, 0, 0, 0] for z in np.arange(0.0, depth + 1e-9, 0.002)]
    T, path = pm.steady_leg(Gantry(), down, 0.015)
    speed = np.linalg.norm(tool_speed(path, T), axis=1)
    assert speed.max() <= 0.015 * 1.01  # min-jerk would reach 1.9 x its average in the middle
    np.testing.assert_allclose(path(0.0), down[0], atol=1e-9)
    np.testing.assert_allclose(path(T), down[-1], atol=1e-6)
    assert T == pytest.approx(depth / 0.015 + 0.4, abs=0.01)


@pytest.mark.parametrize("share", pm.JOIN)
def test_joining_the_line_in_to_the_lowering_lowers_no_faster(share):
    across = [START + [x, 0, 0, 0, 0, 0, 0] for x in np.linspace(0.0, 0.4, 101)]
    down = [across[-1] - [0, 0, z, 0, 0, 0, 0] for z in np.arange(0.0, 0.0601, 0.002)]
    model = Gantry()
    legs = [pm.timed_leg(model, across, 0.15), pm.steady_leg(model, down, 0.015)]
    t, q, qd, starts = pm.joined(legs, share)
    down_speed = -np.gradient(q[:, 2], t)
    assert down_speed.max() <= 0.015 * 1.02
    assert np.abs(qd).max() <= pm.JOINT_MAX_RADPS + 1e-9
    np.testing.assert_allclose(q[-1], down[-1], atol=1e-6)


class StreamArm:
    """A joint_velocity session on a Gantry that follows what it is sent, on a clock of its own."""

    def __init__(self, monkeypatch, q0, force=lambda t: 0.0, cancel_at=None, stuck=False):
        self.q, self.qd, self.t, self.sent = np.array(q0, dtype=float), np.zeros(7), 0.0, 0
        self.force, self.cancel_at, self.stuck, self.open = force, cancel_at, stuck, False
        monkeypatch.setattr(stream, "time", SimpleNamespace(monotonic=lambda: self.t, sleep=self.sleep))

    def sleep(self, dt):
        self.t += dt
        if not self.stuck:
            self.q = self.q + self.qd * dt

    def get_state(self):
        return {}

    def raw_joints(self):
        return self.q.copy()

    def ee_state(self):
        at = self.q[:3] - HAND.apply([0.0, 0.0, rammp_arm.TOOL_Z])
        return SimpleNamespace(position=at, orientation=HAND.as_quat(), force=[self.force(self.t), 0.0, 0.0])

    @contextmanager
    def stream(self, controller):
        assert controller == "joint_velocity"
        self.open = True
        try:
            yield self
        finally:
            self.open = False

    def send(self, qd):
        if self.cancel_at is not None and self.t >= self.cancel_at:
            raise Cancelled()
        self.sent += 1
        self.qd = np.zeros(7) + qd


def ref(T=4.0):
    end = START + [0.2, 0, -0.1, 0, 0, 0, 0]
    t = np.linspace(0.0, T, 201)
    s = np.array([stream.min_jerk(x / T) for x in t])
    return t, START + s[:, :1] * (end - START), s[:, 1:] / T * (end - START)


def run(arm, stages, T=4.0):
    log = []
    return stream.stream_joints(arm, Gantry().fk, ref(T), "approach", log.append, stages=stages), log


STAGES = [(0.0, stream.STOP_FORCE_N, False), (3.0, 6.0, True)]


def test_the_stream_follows_to_the_end_and_closes(monkeypatch):
    arm = StreamArm(monkeypatch, START)
    took, log = run(arm, STAGES)
    assert took < 4.0 + stream.SETTLE_S and not arm.open
    np.testing.assert_allclose(arm.q, ref()[1][-1], atol=np.radians(stream.END_DEG))
    assert len(log) == 1 and log[0].startswith("approach: ")


def test_a_touch_ends_the_lowering_and_only_the_lowering(monkeypatch):
    with pytest.raises(stream.Touched, match="force 7.0 N"):
        run(StreamArm(monkeypatch, START, force=lambda t: 7.0 if t > 3.5 else 0.0), STAGES)
    run(StreamArm(monkeypatch, START, force=lambda t: 7.0 if 1.0 < t < 2.0 else 0.0), STAGES)  # on the way: no stop


def test_the_touch_is_felt_from_the_force_the_lowering_begins_with(monkeypatch):
    run(StreamArm(monkeypatch, START, force=lambda t: 9.0 if t > 1.0 else 0.0), STAGES)  # 9 N all through it: no touch


def test_an_unexpected_push_on_the_way_stops_it(monkeypatch):
    arm = StreamArm(monkeypatch, START, force=lambda t: 13.0 if t > 1.0 else 0.0)
    with pytest.raises(stream.ForceStop, match="force 13.0 N"):
        run(arm, STAGES)
    assert not arm.open and arm.t < 1.1


def test_an_arm_that_does_not_follow_stops_it(monkeypatch):
    arm = StreamArm(monkeypatch, START, stuck=True)
    with pytest.raises(stream.Abort, match="off at"):
        run(arm, STAGES)
    assert not arm.open


@pytest.mark.parametrize("stages", [STAGES, [(0.0, None, False)]])
def test_a_force_that_is_not_a_number_stops_it(monkeypatch, stages):
    """/ee_state is NaN while the arm reports a fault, and NaN is never over a limit: it watched nothing."""
    arm = StreamArm(monkeypatch, START, force=lambda t: float("nan") if t > 1.0 else 0.0)
    with pytest.raises(stream.Abort, match="not a number"):
        run(arm, stages)
    assert not arm.open and arm.t < 1.1


def test_a_cancel_ends_the_stream_within_a_tick(monkeypatch):
    arm = StreamArm(monkeypatch, START, cancel_at=1.0)
    with pytest.raises(Cancelled):
        run(arm, STAGES)
    assert not arm.open and arm.t == pytest.approx(1.0, abs=0.02)


# -- running it ------------------------------------------------------------------------------------------------------


@pytest.fixture
def placing(monkeypatch):
    """run_place on an arm already at `z` when the approach ends as `ends` says; what it calls."""

    def go(z=0.26, ends=None, q0=START, at=START, lower_oven=None):
        arm = SimpleNamespace(not_ready=lambda: None, joints=np.array(at, dtype=float))
        arm.raw_joints = lambda: arm.joints.copy()
        seen = SimpleNamespace(stages=None, released=Mock(return_value=""), progress=[])

        def stream_joints(arm_, fk, motion, label, log, *, stages):
            seen.stages = stages
            arm.joints[2] = z
            if ends is not None:
                raise ends

        monkeypatch.setattr(stream, "stream_joints", stream_joints)
        monkeypatch.setattr(pm, "release_and_back_out", seen.released)
        ctx = SimpleNamespace(
            checkpoint=lambda: None,
            progress=lambda phase, pct, message="", pausable=True: seen.progress.append((phase, pausable)),
        )
        cfg = dict(touch_n=6.0, **({} if lower_oven is None else {"lower_oven": lower_oven}))
        res = dict(approach=dict(t=np.array([0.0, 5.0]), q=None, qd=None, in_by=3.0))
        oven = SimpleNamespace(floor_z=0.20)
        seen.out = lambda: pm.run_place(
            arm, Gantry(), np.asarray(q0), oven, dict(pre=None), cfg, ctx, lambda m: None, res
        )
        return seen

    return go


def test_the_touch_lets_go_and_the_model_comes_down_with_the_hand(placing):
    lower_oven = Mock()
    seen = placing(z=0.245, ends=stream.Touched("6.2 N"), lower_oven=lower_oven)
    assert seen.out() == {"executed": True, "not_home": ""}
    seen.released.assert_called_once()
    (by,) = lower_oven.call_args.args
    assert by == pytest.approx(0.20 + pm.CONTAINER_BELOW - 0.245)
    assert seen.stages == [(0.0, stream.STOP_FORCE_N, False), (3.0, 6.0, True)]
    assert seen.progress == [("approach", False)]  # a streamed motion is never offered to be paused


@pytest.mark.parametrize("ends", [stream.ForceStop("force 13 N"), stream.Abort("40 mm off"), pm.ArmError("e-stopped")])
def test_a_stop_on_the_way_in_holds_the_container(placing, ends):
    seen = placing(ends=ends)
    with pytest.raises(pm.Refused, match="^STOPPED holding the container: "):
        seen.out()
    seen.released.assert_not_called()


def test_an_arm_that_moved_since_the_plan_is_not_sent_anything(placing):
    seen = placing(at=START + [0, 0, 0, 0.05, 0, 0, 0])
    with pytest.raises(pm.Refused, match="re-plan"):
        seen.out()
    assert seen.stages is None


def test_no_room_to_open_keeps_hold():
    arm = Mock()
    arm.raw_joints.return_value = START

    def check(phase, *args):
        raise pm.StageFailed("route", "opening clearance 0.2 cm < 0.5")

    ctx = SimpleNamespace(progress=lambda *args, **kwargs: None, checkpoint=lambda: None)
    with pytest.raises(pm.Refused, match="holding the container, not let go"):
        pm.release_and_back_out(arm, Gantry(), [0.6, 0, 0.4], dict(check_actual=check), ctx, lambda m: None)
    arm.gripper.assert_not_called()


@pytest.mark.parametrize(
    "ends, raises", [(None, None), (stream.Abort("40 mm off"), pm.Refused), (Cancelled(), Cancelled)]
)
def test_once_it_has_let_go_the_world_state_holds_nothing(monkeypatch, ends, raises):
    arm = Mock()
    arm.raw_joints.return_value = START
    arm.gripper_state.return_value = SimpleNamespace(position=pm.RELEASE_OPEN)
    monkeypatch.setattr(pm, "open_to", Mock())
    monkeypatch.setattr(pm, "plan_home", lambda *args: (None, [], "out and home", ""))
    monkeypatch.setattr(stream, "stream_joints", Mock(side_effect=ends))
    ctx = SimpleNamespace(progress=lambda *a, **k: None, checkpoint=lambda: None, write_world_state=Mock())
    cfg = dict(check_actual=lambda *args, **kwargs: None, home_joints=[0.0] * 7, pull_out_speed=0.05)
    with pytest.raises(raises) if raises else contextlib.nullcontext():
        pm.release_and_back_out(arm, Gantry(), [0.3, 0, 0.4], cfg, ctx, lambda m: None)
    ctx.write_world_state.assert_called_once_with(gripper={"holding": None})


@pytest.mark.parametrize("stop", [pm.StageFailed("route", "back-out clearance 0.1 cm"), Cancelled()])
def test_let_go_but_not_pulled_out_still_holds_nothing(monkeypatch, stop):
    arm = Mock()
    arm.raw_joints.return_value = START
    monkeypatch.setattr(pm, "open_to", Mock())
    monkeypatch.setattr(pm, "pull_out", Mock(side_effect=stop))
    ctx = SimpleNamespace(progress=lambda *a, **k: None, checkpoint=lambda: None, write_world_state=Mock())
    with pytest.raises(pm.Refused if isinstance(stop, pm.Refused) else Cancelled):
        pm.release_and_back_out(arm, Gantry(), [0.3, 0, 0.4], {}, ctx, lambda m: None)
    ctx.write_world_state.assert_called_once_with(gripper={"holding": None})


def test_a_gripper_that_did_not_open_still_holds(monkeypatch):
    arm = Mock()
    arm.raw_joints.return_value = START
    monkeypatch.setattr(pm, "open_to", Mock(side_effect=pm.Refused("STOPPED: the gripper only opened to 0.80")))
    ctx = SimpleNamespace(progress=lambda *a, **k: None, checkpoint=lambda: None, write_world_state=Mock())
    cfg = dict(home_joints=[0.0] * 7, pull_out_speed=0.075)
    monkeypatch.setattr(pm, "plan_home", lambda *args: (None, [], "out", ""))
    with pytest.raises(pm.Refused, match="only opened"):
        pm.release_and_back_out(arm, Gantry(), [0.3, 0, 0.4], cfg, ctx, lambda m: None)
    ctx.write_world_state.assert_not_called()


# -- the pull-out ----------------------------------------------------------------------------------------------------

PRE = [0.20, 0.0, 0.50]  # 40 cm back from START; its height is not the pull-out's


def test_the_pull_out_goes_back_and_up_a_little_at_once():
    at = np.array([q[:3] for q in pm.pull_out(Gantry(), START, PRE, {}, 0.4)])
    back, up = START[0] - at[:, 0], at[:, 2] - START[2]
    np.testing.assert_allclose(at[0], START[:3], atol=1e-9)
    np.testing.assert_allclose(at[-1], [PRE[0], PRE[1], START[2] + 0.01], atol=1e-9)
    assert np.all(np.diff(back) > 0)  # no lift: every step goes back ...
    assert np.all(np.diff(up) < np.diff(back) / 2)  # ... much more than up ...
    assert np.all(np.diff(up) > -1e-12) and up[1] > 0  # ... and never down, from the first one on
    slope = np.diff(up) / np.diff(back)
    assert np.all(np.diff(slope) < 1e-9)  # a curve, levelling off
    np.testing.assert_allclose(up[back >= pm.PULL_OUT_RISE_OVER - 1e-9], 0.01, atol=1e-9)


def test_only_the_rise_off_the_glass_may_be_near_it():
    seen = []

    def check(phase, qs, carrying, fingers, on_floor):
        seen.append((START[0] - qs[0][0], START[0] - qs[-1][0], carrying, fingers, on_floor))

    pm.pull_out(Gantry(), START, PRE, dict(check_actual=check), 0.4)
    (a, b, *rise), (c, d, *level) = seen
    assert rise == [False, 0.4, True] and level == [False, 0.4, False]
    assert a == 0 and b == c == pytest.approx(pm.PULL_OUT_RISE_OVER, abs=0.005) and d == pytest.approx(0.4)


def test_a_pull_out_the_arm_cannot_follow_is_refused():
    class Short(Gantry):
        def ik(self, pos, quat, seed, **kwargs):
            return None if pos[0] < 0.5 else super().ik(pos, quat, seed)

    with pytest.raises(pm.Refused, match="back-out: the arm can't go straight back 10 cm of 40"):
        pm.pull_out(Short(), START, PRE, {}, 0.4)


def test_ik_that_wanders_off_the_curve_is_refused():
    class Off(Gantry):
        def ik(self, pos, quat, seed, **kwargs):
            return super().ik(np.add(pos, [0, 0.02 if pos[0] < 0.4 else 0, 0]), quat, seed)

    with pytest.raises(pm.Refused, match="cm off its way"):
        pm.pull_out(Off(), START, PRE, {}, 0.4)


# -- the way home ----------------------------------------------------------------------------------------------------

CFG = dict(pull_out_speed=0.075, stream_speed=0.15, home_speed_scale=0.5, home_joints=[0.0] * 7)
OUT_END = START + [-0.3, 0, 0.01, 0, 0, 0, 0]


def out_leg():
    t = np.linspace(0.0, 6.0, 301)
    s = np.array([stream.min_jerk(x / 6.0) for x in t])
    return SimpleNamespace(t=t, q=START + s[:, :1] * (OUT_END - START), qd=s[:, 1:] / 6.0 * (OUT_END - START))


def home_plan(peak=0.2):
    end = OUT_END + [0, 0, peak, 0, 0, 0, 0]
    t = np.linspace(0.0, 2.0, 101)
    s = np.array([stream.min_jerk(x / 2.0) for x in t])
    q = OUT_END + s[:, :1] * (end - OUT_END)
    return SimpleNamespace(success=True, message="", t=t, q=q, qd=s[:, 1:] / 2.0 * (end - OUT_END))


def blended(overlap_s):
    """cuRobo's blend: the legs' moves added up, the second begun `overlap_s` before the first ends."""

    def blend(legs, blend_radius, speed_scale, deadline=None):
        (out, home), (_, scale) = legs, speed_scale
        T1, T2 = out.t[-1], home.t[-1] / scale
        over = overlap_s if blend_radius[0] > 0 else 0.0
        t = np.linspace(0.0, T1 + T2 - over, 601)

        def at(leg, x, T):
            return np.array([np.interp(np.clip(x, 0, T), leg.t * T / leg.t[-1], leg.q[:, j]) for j in range(7)]).T

        q = at(out, t, T1) + at(home, t - (T1 - over), T2) - home.q[0]
        return SimpleNamespace(success=True, message="", t=t, q=q, qd=np.gradient(q, t, axis=0))

    return Mock(side_effect=blend)


def way_out(home, blend=None, check_home=lambda qs, fingers: None, check_actual=lambda *args: None):
    arm, log = SimpleNamespace(blend=blend or blended(0.5)), []
    cfg = dict(CFG, check_home=check_home, check_actual=check_actual)
    motion, stages, label, why = pm.plan_home(arm, out_leg(), home, 0.4, cfg, 9e9, log.append)
    assert bool(why) == (label == "out")
    return motion, stages, label, log, arm.blend


def test_curobo_chains_out_and_home_into_one_motion():
    home = home_plan()
    (t, q, qd), stages, label, log, blend = way_out(home)
    assert label == "out and home" and log == []
    legs, radii = blend.call_args.args
    np.testing.assert_allclose(legs[0].q, out_leg().q)
    assert legs[1] is home and radii == [pm.HOME_BLEND_M] and pm.HOME_BLEND_M > 0  # not stopping between them
    assert blend.call_args.kwargs == dict(speed_scale=[1.0, 0.5], deadline=9e9)  # only home is scaled
    np.testing.assert_allclose(q[-1], home.q[-1], atol=1e-6)
    home_from = t[-1] - 2.0 / 0.5
    assert stages == [(0.0, stream.STOP_FORCE_N, False), (pytest.approx(home_from + 0.2), pm.HOME_FORCE_N, False)]


def test_the_chained_motion_is_held_to_the_checks_where_each_applies():
    out_checked, home_checked = [], []
    home = home_plan()
    (t, q, _), *_ = way_out(
        home, check_home=lambda qs, f: home_checked.append(len(qs)), check_actual=lambda *a: out_checked.append(a)
    )
    ((phase, qs, *rest),) = out_checked
    assert (phase, rest) == ("out", [False, 0.4, True])
    np.testing.assert_allclose(qs, q[t <= t[-1] - 2.0 / 0.5])  # until the way home begins
    assert home_checked == [len(q)]


def test_a_corner_that_meets_something_is_not_cut():
    calls = []

    def check_home(qs, fingers):
        calls.append(len(qs))
        if len(calls) == 1:
            raise pm.StageFailed("route", "home clearance -1.0 cm")

    _, _, label, log, blend = way_out(home_plan(), check_home=check_home)
    assert label == "out and home" and log == []
    assert [c.args[1] for c in blend.call_args_list] == [[pm.HOME_BLEND_M], [0.0]]


def test_no_joint_goes_faster_than_the_stream_may():
    (t, q, qd), *_ = way_out(home_plan(peak=8.0))
    assert np.abs(qd).max() == pytest.approx(pm.JOINT_MAX_RADPS)
    np.testing.assert_allclose(qd[200:400], np.gradient(q, t, axis=0)[200:400], atol=0.02)


@pytest.mark.parametrize("why", ["no plan", "IK_FAIL", "blend refused", "the wall"])
def test_a_refused_way_home_stops_in_front_of_the_opening(why):
    def check_home(qs, fingers):
        if why == "the wall":
            raise pm.StageFailed("route", "home clearance -1.0 cm < 0.0 (arm_forearm_link vs left_of_start_door_0)")

    home = None if why == "no plan" else home_plan()
    if why == "IK_FAIL":
        home = SimpleNamespace(success=False, message="IK_FAIL", q=[])
    refused = Mock(return_value=SimpleNamespace(success=False, message="BAD_LEG", q=[]))
    blend = refused if why == "blend refused" else None
    (t, q, qd), stages, label, log, _ = way_out(home, blend, check_home)
    assert label == "out" and stages == [(0.0, stream.STOP_FORCE_N, False)]
    np.testing.assert_allclose(q, out_leg().q)
    assert len(log) == 1 and log[0].startswith("NOT going home")
    if why == "blend refused":
        assert "BAD_LEG" in log[0]


# -- letting go and coming out ---------------------------------------------------------------------------------------


@pytest.fixture
def coming_out(monkeypatch):
    """release_and_back_out on a Gantry whose cuRobo answers `home`: the arm, and the motion streamed."""

    def go(home, cfg=CFG):
        arm, sent = Mock(), Mock()
        arm.raw_joints.return_value = START
        arm.gripper_state.return_value = SimpleNamespace(position=pm.RELEASE_OPEN)
        arm.plan_to_joints.return_value = home
        arm.blend = blended(0.5)
        monkeypatch.setattr(pm, "open_to", Mock())
        monkeypatch.setattr(stream, "stream_joints", sent)
        ctx = SimpleNamespace(progress=lambda *a, **k: None, checkpoint=lambda: None, write_world_state=Mock())
        cfg = dict(cfg, check_actual=lambda *args, **kwargs: None)
        why = pm.release_and_back_out(arm, Gantry(), [0.3, 0, 0.4], cfg, ctx, lambda m: None)
        sent.assert_called_once()
        return arm, sent.call_args.args[2], why

    return go


NO_WAY_HOME = SimpleNamespace(success=False, message="IK_FAIL", q=[])


def test_the_hand_does_not_lift_before_it_pulls_out(coming_out):
    _, (t, q, qd), _ = coming_out(NO_WAY_HOME)
    back, up = START[0] - q[:, 0], q[:, 2] - START[2]
    assert np.all(up <= back / 2 + 1e-6)
    np.testing.assert_allclose(q[-1], OUT_END, atol=1e-6)


def test_the_pull_out_goes_at_its_own_speed(coming_out):
    _, (t, q, qd), _ = coming_out(NO_WAY_HOME)
    speed = np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1) / np.diff(t)
    assert t[-1] == pytest.approx(0.30 / 0.075, rel=0.02)
    assert speed.max() < 0.145  # min-jerk: 1.9 x its average at most; at stream_speed it was 0.28


def test_the_way_home_is_planned_from_where_the_pull_out_really_ends(coming_out):
    arm, (t, q, _), why = coming_out(NO_WAY_HOME)
    np.testing.assert_array_equal(arm.plan_to_joints.call_args.args[1], q[-1])  # exactly: cuRobo's blend asks 1e-5 rad
    assert why == "IK_FAIL"  # said in the result, for the panel


def test_out_and_home_is_sent_as_one(coming_out):
    arm, (t, q, qd), why = coming_out(home_plan())
    assert why == ""
    np.testing.assert_allclose(q[-1], home_plan().q[-1], atol=1e-6)


# -- the node's part -------------------------------------------------------------------------------------------------


def the_place(cfg):
    """(the node's _place, to call; the node) with `cfg`, its module not imported."""
    node_file = Path(pm.__file__).with_name("microwave_place_node.py")
    tree = ast.parse(node_file.read_text())
    capability = next(n for n in tree.body if getattr(n, "name", None) == "Capability")
    body = [n for n in capability.body if getattr(n, "name", None) == "_place"]
    scope = dict(np=np, place_motion=pm)
    for n in tree.body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "").endswith("_MAX_MPS"):
            scope[n.targets[0].id] = ast.literal_eval(n.value)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(node_file), "exec"), scope)
    node = SimpleNamespace(cfg=cfg, arm=Mock())
    return lambda: scope["_place"](node, Mock(), True, SimpleNamespace(checkpoint=lambda: None), Mock()), node


@pytest.mark.parametrize("speed", [0.12, 0.0, -0.01])
def test_a_lowering_speed_the_glass_should_not_meet_is_refused_before_anything(speed):
    """0.12 is what microwave_place's lower_speed was: a deployment's leftover must not become this one."""
    place, node = the_place(dict(lowering_speed=speed, pull_out_speed=0.05))
    with pytest.raises(pm.Refused, match="lowering_speed"):
        place()
    node.arm.raw_joints.assert_not_called()


@pytest.mark.parametrize("speed", [0.16, 0.0, -0.01])
def test_a_pull_out_speed_that_cannot_run_is_refused_before_anything(speed):
    """Found out once the container is let go, it would leave the hand in the oven."""
    place, node = the_place(dict(lowering_speed=0.015, pull_out_speed=speed))
    with pytest.raises(pm.Refused, match="pull_out_speed.*nothing moved"):
        place()
    node.arm.raw_joints.assert_not_called()


# -- what is left of the start -----------------------------------------------------------------------------------------


class FarAway:
    """Nothing of the arm or the container is within the clearance query's reach of any wall."""

    def fk(self, q):
        return np.eye(4)

    def clearance(self, *args):
        return 9.0, ""


def test_a_start_nowhere_near_the_oven_is_refused_and_can_be_stopped(monkeypatch):
    """The wall was moved nearer for ever when nothing was beside it (the arm at home, the opening 1 m off)."""
    checker = SimpleNamespace(bodies=[], clearance=lambda q, closed: (9.0, ""), close=lambda: None)
    monkeypatch.setattr(pm, "Checker", lambda model, boxes: checker)
    oven = SimpleNamespace(to_oven=lambda P: np.zeros((1, 3)), box=lambda *args: {})
    passes = Mock()
    assert left_wall.left_edge(FarAway(), FarAway(), START, oven, (-0.4, -0.3), checkpoint=passes) == (-np.inf, "")
    assert 1 <= passes.call_count <= 10
    with pytest.raises(pm.Refused, match="Get Ready for Microwave first"):
        left_wall.walls(FarAway(), FarAway(), START, oven, 0.03, 0.005)

    def stop():
        raise Cancelled()

    with pytest.raises(Cancelled):
        left_wall.left_edge(FarAway(), FarAway(), START, oven, (-0.4, -0.3), checkpoint=stop)


# -- locating --------------------------------------------------------------------------------------------------------


@pytest.fixture
def no_fit_process(monkeypatch):
    from microwave_place import fit_worker

    monkeypatch.setattr(fit_worker, "start", lambda: None)
    fit = dict(point=[0.9, 0.0, 0.3], insertion_axis=[1.0, 0, 0], floor_z=0.3, opening_corners=np.zeros((4, 3)))
    monkeypatch.setattr(fit_worker, "fit", lambda shot, checkpoint: dict(fit))


def locate(replies, frames=2, **kwargs):
    camera = Mock()
    camera.collect.side_effect = replies
    out = microwave_detection.locate(
        None, "arm_mount", (), frames, 5.0, 0.02, 3.0, lambda m: None, camera=camera, **kwargs
    )
    return out, camera


NOTHING = (None, "SAM3 found no 'inside of microwave'")
SHOT = (dict(depth_m=None, K=None, world_T_cam=None, mask=None, stamp=0.0), None)


def test_a_shut_door_is_refused_after_a_few_frames(no_fit_process):
    camera = Mock()
    camera.collect.side_effect = [NOTHING] * 10
    with pytest.raises(microwave_detection.NotLocated, match="is its door open"):
        microwave_detection.locate(None, "arm_mount", (), 2, 5.0, 0.02, 3.0, lambda m: None, camera=camera)
    assert camera.collect.call_count == microwave_detection.NOT_OPEN_FRAMES


def test_a_few_frames_without_the_cavity_are_not_a_shut_door(no_fit_process):
    out, _ = locate([NOTHING] * (microwave_detection.NOT_OPEN_FRAMES - 1) + [SHOT] * 2)
    assert out["detected"] == 2
    out, _ = locate([SHOT] + [NOTHING] * 6 + [SHOT])  # seen once: open
    assert out["detected"] == 2
    no_depth = (None, "no depth frame or camera_info at SAM3's frame")
    out, _ = locate([NOTHING, NOTHING, NOTHING, no_depth, NOTHING, NOTHING, SHOT, SHOT])
    assert out["detected"] == 2


def test_scene_offset_moves_the_opening_and_its_glass(no_fit_process):
    out, _ = locate([SHOT] * 2, offset_m=[0.01, 0.0, -0.038])
    assert out["fit"]["point"] == pytest.approx([0.91, 0.0, 0.262]) and out["point"] == pytest.approx(
        [0.91, 0.0, 0.262]
    )
    assert out["fit"]["floor_z"] == pytest.approx(0.262) and out["floor_z"] == pytest.approx(0.262)
    np.testing.assert_allclose(out["fit"]["opening_corners"], [[0.01, 0.0, -0.038]] * 4)


def test_pooled_depth_is_the_median_of_what_is_seen():
    frames = [np.array([[0, 5, 0, 2]]), np.array([[0, 7, 4, 1]]), np.array([[0, 0, 6, 3]])]
    assert microwave_detection._pooled(frames).tolist() == [[0.0, 5.0, 4.0, 2.0]]
