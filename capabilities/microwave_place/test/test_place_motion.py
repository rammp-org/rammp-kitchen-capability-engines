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
    for name in ("open_to", "plan_line", "cavity_line"):
        monkeypatch.setattr(pm, name, lambda *args, **kwargs: [START])
    monkeypatch.setattr(pm, "plan_home", lambda *args: (None, [], "out and home", ""))
    monkeypatch.setattr(stream, "stream_joints", Mock(side_effect=ends))
    ctx = SimpleNamespace(progress=lambda *a, **k: None, checkpoint=lambda: None, write_world_state=Mock())
    cfg = dict(check_actual=lambda *args, **kwargs: None, home_joints=[0.0] * 7)
    with pytest.raises(raises) if raises else contextlib.nullcontext():
        pm.release_and_back_out(arm, Gantry(), [0.6, 0, 0.4], cfg, ctx, lambda m: None)
    ctx.write_world_state.assert_called_once_with(gripper={"holding": None})


# -- the way home ----------------------------------------------------------------------------------------------------


def way_out(home, check_home=lambda qs, fingers: None, check_actual=lambda *args: None):
    up = [START + [0, 0, z, 0, 0, 0, 0] for z in (0.0, 0.005, 0.01)]
    back = [up[-1] - [x, 0, 0, 0, 0, 0, 0] for x in np.linspace(0.0, 0.3, 31)]
    cfg = dict(stream_speed=0.15, home_speed_scale=0.5, check_home=check_home, check_actual=check_actual)
    log = []
    (t, q, qd), stages, label, why = pm.plan_home(Gantry(), up, back, home, 0.4, cfg, log.append)
    assert bool(why) == (label == "out")
    return q, back[-1], stages, label, log


def home_plan():
    start, end = START + [-0.3, 0, 0.01, 0, 0, 0, 0], START + [-0.3, 0.2, 0.2, 0, 0, 0, 0]
    t = np.linspace(0.0, 2.0, 41)
    s = np.array([stream.min_jerk(x / 2.0) for x in t])
    q = start + s[:, :1] * (end - start)
    return SimpleNamespace(success=True, message="", t=t, q=q, qd=s[:, 1:] / 2.0 * (end - start))


def test_out_and_home_is_one_motion():
    home = home_plan()
    q, _, stages, label, log = way_out(home)
    assert label == "out and home" and log == []
    np.testing.assert_allclose(q[-1], home.q[-1], atol=1e-6)
    assert stages[0] == (0.0, stream.STOP_FORCE_N, False) and stages[1][1] == pm.HOME_FORCE_N  # watched all the way


def test_the_way_home_is_planned_from_where_the_back_out_really_ends(monkeypatch):
    arm, end = Mock(), START + [-0.3, 0, -0.02, 0, 0, 0, 0]
    arm.raw_joints.return_value = START
    arm.gripper_state.return_value = SimpleNamespace(position=pm.RELEASE_OPEN)
    arm.plan_to_joints.return_value = SimpleNamespace(success=False, message="IK_FAIL", q=[])
    for name in ("open_to", "plan_line"):
        monkeypatch.setattr(pm, name, lambda *args, **kwargs: [START, START + [0, 0, 0.01, 0, 0, 0, 0]])
    monkeypatch.setattr(pm, "cavity_line", lambda *args, **kwargs: [START + [0, 0, 0.01, 0, 0, 0, 0], end])
    monkeypatch.setattr(stream, "stream_joints", Mock())
    ctx = SimpleNamespace(progress=lambda *a, **k: None, checkpoint=lambda: None, write_world_state=Mock())
    cfg = dict(check_actual=lambda *args, **kwargs: None, home_joints=[0.0] * 7, stream_speed=0.15)
    why = pm.release_and_back_out(arm, Gantry(), [0.3, 0, 0.4], cfg, ctx, lambda m: None)
    np.testing.assert_allclose(arm.plan_to_joints.call_args.args[1], end)
    assert why == "IK_FAIL"  # said in the result, for the panel


@pytest.mark.parametrize("why", ["no plan", "IK_FAIL", "the wall"])
def test_a_refused_way_home_stops_in_front_of_the_opening(why):
    def check_home(qs, fingers):
        if why == "the wall":
            raise pm.StageFailed("route", "home clearance -1.0 cm < 0.0 (arm_forearm_link vs left_of_start_door_0)")

    home = None if why == "no plan" else home_plan()
    if why == "IK_FAIL":
        home = SimpleNamespace(success=False, message="IK_FAIL", q=[])
    q, end, stages, label, log = way_out(home, check_home)
    assert label == "out" and len(stages) == 1
    np.testing.assert_allclose(q[-1], end, atol=1e-6)
    assert len(log) == 1 and log[0].startswith("NOT going home")


# -- the node's part -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("speed", [0.12, 0.0, -0.01])
def test_a_lowering_speed_the_glass_should_not_meet_is_refused_before_anything(speed):
    """0.12 is what microwave_place's lower_speed was: a deployment's leftover must not become this one."""
    node_file = Path(pm.__file__).with_name("microwave_place_node.py")
    tree = ast.parse(node_file.read_text())
    capability = next(n for n in tree.body if getattr(n, "name", None) == "Capability")
    body = [n for n in capability.body if getattr(n, "name", None) == "_place"]
    limit = next(n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "LOWERING_MAX_MPS")
    scope = dict(np=np, place_motion=pm, LOWERING_MAX_MPS=ast.literal_eval(limit.value))
    exec(compile(ast.Module(body=body, type_ignores=[]), str(node_file), "exec"), scope)
    node = SimpleNamespace(cfg=dict(lowering_speed=speed), arm=Mock())
    with pytest.raises(pm.Refused, match="lowering_speed"):
        scope["_place"](node, Mock(), True, SimpleNamespace(checkpoint=lambda: None), Mock())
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
