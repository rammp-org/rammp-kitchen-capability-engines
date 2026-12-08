"""The reach-out's lid off (tasks/reach_lid_off): the compliant reach-out
press as the whole run — the knob looked at from the look pose, the press
once more where it is not up, the grip, the lift, the carry and the
set-down — with the arm, the cameras and the planner faked; and its
reachability on flatbot's URDF for the boxes of 2026-10-27/28."""

import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import setdown_flown as flown
import test_reach_press as trp
from conftest import fixture_path, flatbot_urdf

from box_opening.constants import FINGERS_PAST_MODEL_M, GAINS_MEDIUM, HOME_NO_BODY_SPEED
from box_opening.models.container import ContainerModel, ContainerPose, load_press_demo
from box_opening.tasks import depth_press as dp
from box_opening.tasks import reach_lid_off as rlo
from box_opening.tasks import reach_press as rp

# The 2026-10-21 HOME (conftest.HOME_20261021): this file's recorded runs and poses were built on it.
pytestmark = pytest.mark.usefixtures("home_20261021")

PINK = trp.PINK
BUTTON = trp.BUTTON  # (0.66, -0.57, 0.40): the fake fk's box
UP = (BUTTON[0], BUTTON[1], BUTTON[2] + 0.009)  # the aim's press point on a popped knob: its top
KNOB_ON = 0.39  # the knuckle closed on the knob (bench 2026-08-26: 0.387)
AIR = 0.79  # ... closed on air


def test_the_grip_goes_by_the_lid_where_the_hold_held_the_pads_not_by_the_scene_cameras_top():
    """Owner 2026-10-30: the scene camera gives a general location. The lid
    the grip goes by is GRIP_LID_ABOVE_HELD_M (4 mm) above where the hold
    held the pads, whatever the press's top: 10:58's scene camera put the
    top 15.8 mm above the touch, the grip went 7.4 mm above it (the button's
    travel) plus the lid's rise, and closed on air. Without a hold, the
    press's top."""
    assert rlo.GRIP_LID_ABOVE_HELD_M == pytest.approx(0.004)
    assert rlo.grip_lid_z(0.3097) == 0.3097
    for top in (0.3097, 0.300, 0.3426):  # 13:43's top within the travel, one below the pads, 10:58's 15.8 mm above
        assert rlo.grip_lid_z(top, 0.3056) == pytest.approx(0.3056 + 0.004)
    assert rlo.grip_lid_z(0.3426, 0.3268) == pytest.approx(0.3308)  # 10:58: 3.5 mm lower than it went (0.3343)


def test_with_no_hold_the_grip_goes_down_to_where_the_presss_pads_met_the_button_not_the_cameras_top(monkeypatch):
    """Flatbot 2026-11-30 17:56 (flown.RUN1130_*, on flatbot's URDF): the aim put the button's top at 0.248 over
    a table at 0.135; the press's watch met it with the pads at 0.297, 50 mm higher; the push slid and let the
    springs go, so no hold. The grip went by the cameras' top: its way down ended with the closed pads 2 mm
    under 0.248, and its watch met the lid with the pads at 0.279, 34 mm over that end — the owner saw the
    fingers push the lid down too far. It goes by where the press's pads met the button instead, as the
    cameras measure a top (met_top_z: the pads' ends, FINGERS_PAST_MODEL_M past the point the watch measures,
    and a leaning hand's corner under their middle): the way down ends at 0.275, and the touch comes 4 mm
    before that end — within 10 mm of it, and above it, so the watch still meets the lid. A hold still wins."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import ArmChain, mat_to_quat_xyzw
    from box_opening.tasks.press_contact import pads_z

    chain = ArmChain(root="arm_mount", path=flatbot_urdf())
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    # the run's own heights from its joints: where the press's watch and the grip's met something
    assert pads_z(chain, flown.RUN1130_Q_MET) == pytest.approx(flown.RUN1130_MET_Z, abs=3e-4)
    assert pads_z(chain, flown.RUN1130_Q_TOUCH) == pytest.approx(flown.RUN1130_TOUCH_Z, abs=3e-4)
    pressing = mat_to_quat_xyzw(np.asarray(chain.fk(flown.RUN1130_Q_MET)[0], float))
    met = rlo.met_top_z(flown.RUN1130_MET_Z, pressing)
    assert dp._lean_deg(pressing) < 1.0 and met == pytest.approx(flown.RUN1130_MET_Z - FINGERS_PAST_MODEL_M, abs=3e-4)
    # the grip's way down from 60 mm over where that day's last stretch began, the hand as it came down
    cfg = load_press_demo(PINK)
    R, t = chain.fk(flown.RUN1130_Q_DOWN)
    quat = [float(v) for v in mat_to_quat_xyzw(np.asarray(R, float))]
    q0 = chain.nearest_solution(flown.RUN1130_Q_DOWN, [float(t[0]), float(t[1]), float(t[2]) + 0.06], quat)

    def end(lid_z):
        grip, why = rlo.grip_descent(chain, cfg, q0, quat, lid_z)
        assert why is None
        return pads_z(chain, grip.legs[-1][1][-1])

    flew = end(rlo.grip_lid_z(flown.RUN1130_TOP_Z))  # the cameras' top: as it flew
    assert flown.RUN1130_TOUCH_Z - flew == pytest.approx(0.0337, abs=0.001)
    now = end(rlo.grip_lid_z(flown.RUN1130_TOP_Z, None, met))
    assert now == pytest.approx(met - rlo.GRIP_BELOW_LID_M, abs=1e-4)
    assert 0.0 < flown.RUN1130_TOUCH_Z - now <= 0.010
    assert flown.RUN1130_TOUCH_Z - now == pytest.approx(0.004, abs=0.001)
    # a hold, where there is one, still wins; neither, the cameras' top
    assert rlo.grip_lid_z(flown.RUN1130_TOP_Z, 0.2903, met) == pytest.approx(0.2903 + rlo.GRIP_LID_ABOVE_HELD_M)
    assert rlo.grip_lid_z(flown.RUN1130_TOP_Z, None, None) == flown.RUN1130_TOP_Z
    # a hand leaning 30 deg meets the top with its pads' corner, 5.5 mm under their middle
    leaning = rp.reach_quat(ContainerModel.load(PINK), (0.6, -0.4), 30.0)
    assert dp._lean_deg(leaning) == pytest.approx(30.0, abs=0.1)
    assert rlo.met_top_z(0.30, leaning) == pytest.approx(0.30 - FINGERS_PAST_MODEL_M - 0.0055, abs=1e-4)
    assert rlo.met_top_z(0.30) == pytest.approx(0.30 - FINGERS_PAST_MODEL_M)


class _Chain(trp._Chain):
    """test_reach_press's fake chain, with an IK for the lid's spot."""

    def __init__(self, refuse=(), unreachable=()):
        super().__init__(refuse)
        self.unreachable = unreachable
        self.solved = []

    def nearest_solution(self, q_start, xyz, quat, seeds=()):
        self.solved.append(list(xyz))
        if any(what(xyz) for what in self.unreachable):
            return None
        return np.zeros(7)


class _Rec(trp._Rec):
    def __init__(self):
        super().__init__()
        self.plans = []  # (leg name, how many events came before it was planned)
        self.planning = 0  # plans in progress now
        self.most_at_once = 0  # ... and the most there ever were
        self.aim_hits = []  # (each aim's tag, the agreeing hits it asked for: None, the reach-out's)
        self.setdowns = []  # (each set-down's spot, what its watch felt), in order


class _Felt:
    """reach_lid_off.SetdownContact's stand-in: what the set-down's watch felt, as the release asks
    it (credible, refusal, record)."""

    WHY = {
        "never": "the touch ended 8 mm under where the plan has the lid meet the table and the arm felt no table",
        "held": "something held the lid up 60 mm over where the plan has it meet the table (more than 35)",
        "failed": "the set-down's watch failed (boom) and the descent was stopped there",
    }

    def __init__(self, how):
        self.how = how

    def credible(self):
        return self.how == "met"

    def refusal(self):
        return None if self.how == "met" else (self.how, self.WHY[self.how])

    def record(self):
        met = self.how in ("met", "held")
        out = {
            "watched": True,
            "met": met,
            "credible": self.credible(),
            "verdict": None if self.credible() else self.how,
        }
        if met:
            out.update(above_top_mm=12.0 if self.how == "met" else 60.0, cut=True, cut_mm=20.0)
        return out


def _walk_or_turn(ctx_, q_look, slide, start, quat, top_z=None):
    """reach_press.walk_or_turn for the fake chain: the turn in place where
    the slide ends, as test_reach_press._way_down's."""
    turn = [[float(v) for v in slide[-1]], [float(v) + 0.01 for v in slide[-1]]]
    return dp.WayDown(turn, list(trp.DOWN_QUAT), 0.0, False), None


def _full_flow(
    ctx,
    monkeypatch,
    tmp_path,
    aims,
    knuckle=KNOB_ON,
    slipped=False,
    top=None,
    press_only=False,
    chain=None,
    extent=None,
    ends=None,
    home_refusals=0,
    scene="table",
    refuse_carry=False,
    rise=None,
    at_spot_stop=None,
    one_motion=True,
    from_press=False,
    setdown="met",
    touch_table=False,
    before_hold=None,
    met=None,
    hover=False,
    check_open=True,
    spot_before=False,
    microwave=None,
):
    """run_reach_press as a full run (compliant --depth-press, no
    --press-only), everything faked: `aims` the wrist's aims in order, each
    (press point, knob mm) or None — the look's, then each after a press
    (and its recheck); `knuckle` what closing on the knob reads (a list:
    each close's in turn, the last for every one after), `slipped`
    whether the fingers read AIR at the table (the lid slipped out after
    the lift's top); `top` what they read at each lift's top (a list:
    each lift's in turn, the last for every one after; an entry a list
    itself: each reading there in turn, the last for every one after; None
    in it: no reading; None: as the close left them); `extent` the table
    the scene camera saw (no room map: the lid goes beside the box, in its
    zone); `ends`: {n: (outcome, info)} for the n-th goal sent; `scene` the scene camera's (the
    default: a flat table 0.3 m round the box, _table(r=0.3); None: no camera data,
    and so no table measured for the lid to go on); `setdown` what the
    set-down's watch felt (_Felt: "met", the lid met the table where the
    plan has it; "never", "held", "failed": it did not, and the lid is not
    let go; a _Felt of the test's own; a list: each spot's in turn, the last
    for every one after; None: the real watch, which the fake
    client feeds nothing). The
    table the set-down goes by is the cameras' (the fake chain's fk stands
    still, and its fingers' hold says nothing of the lid's top) unless
    `touch_table`: then setdown_table_z's own, the cameras' table moved by
    where that fk has the fingers hold the knob (_touch_table_z); `before_hold`
    called with each hold's arguments before its stand-in holds, the hold's verdict where it returns one;
    `met`, where each press's watch had the pads meet the button (the hold's seen["met_z"]; None: nothing met);
    `rise` depth_press.rise_back_up's stand-in (None:
    back up the stroke); `at_spot_stop()` what else happens at the lid's
    stop after the lift (_choose_spot, its event "spot-stop": no wrist look
    since 2026-12-03); `one_motion` False: the grip's lookahead plans the lift alone,
    as before the close flew on to the set-down — the lift, then the stop
    there, then the carry; `from_press` True: the first press's hold goes
    straight on to the grip (GRIP_FROM_PRESS), else the way back, the look
    and the grip from the look pose, as after that grip missed; `hover`
    True: the look from over the lid in place of the way back
    (HOVER_CHECK), the wrist's frame and its lens in the hand handed to its
    plan and the button taken for in view (the fake fk places no camera;
    None: as True, with no wrist frame for it), else off, as before it was
    written; `check_open` the run's (press_demo's --check-open): True, the
    look after the press, as these tests were written; False, the node's
    default since 2026-12-03. `spot_before` True: the lid's spot chosen before the press, as the run chooses it
    (rlo.choose_spot_before_press); else none is (it chooses None: the search after the lift on the
    scene camera's map, as these runs were written); `microwave` the scene fix's (scene_source.MicrowaveSeen;
    None: the segmenter boxed none). Returns (exit code, the record, the chain, the run log's rows)."""
    from conftest import leg as make_leg

    from box_opening.runtime import approach
    from box_opening.runtime.runner import Runner

    monkeypatch.setenv("BOX_OPENING_STATE", str(tmp_path))  # never the robot's own gripper.json
    rec = _Rec()
    cfg = load_press_demo(PINK)
    ctx.model = ContainerModel.load(PINK)
    ctx.press_cfg = cfg
    ctx.lid_drop = ctx.lid_drops = None  # the run resolves its own
    ctx.worlds.table_extent = extent
    chain = chain or _Chain()
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    monkeypatch.setattr(approach, "_gravity", lambda: trp._Gravity())
    monkeypatch.setattr(rp, "oblique_aim_available", lambda: True)
    refusals = {"home": home_refusals}

    def plan(ctx_, state, name, target, world, speed):
        rec.plans.append((name, len(rec.events)))
        rec.planning += 1  # the planner serves one plan at a time
        rec.most_at_once = max(rec.most_at_once, rec.planning)
        try:
            if name == "lid:carry" and refuse_carry:
                raise RuntimeError("planning failed for lid:carry: MotionGenStatus.IK_FAIL")
            if name == "home" and refusals["home"] > 0:
                refusals["home"] -= 1
                raise RuntimeError("planning failed for home: MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION")
            start = list(state.joints)
            lg = make_leg(
                name,
                start=start,
                end=[0.0] * 7 if name == "home" else [v + 0.05 for v in start],
                speed=speed,
                world=world[0],
            )
            lg.target = target
            return lg, state
        finally:
            rec.planning -= 1

    monkeypatch.setattr(rp, "_plan_motion", plan)
    if not touch_table:
        monkeypatch.setattr(rlo, "setdown_table_z", lambda ctx_, table_z, fix_, q_grip=None: (float(table_z), None))
    if setdown is not None:
        felts = list(setdown) if isinstance(setdown, list | tuple) else [setdown]

        def felt(ctx_, legs, carry):
            how = felts.pop(0) if len(felts) > 1 else felts[0]
            carry.contact = how if isinstance(how, _Felt) else _Felt(how)
            rec.setdowns.append((carry.drop, carry.contact.how))
            return carry.contact

        monkeypatch.setattr(rlo, "watch_setdown", felt)
    if isinstance(scene, str):
        scene = _table(r=0.3)  # a small one: every spot on it is judged in each of these runs
    monkeypatch.setattr(rlo, "GRIP_FROM_PRESS", from_press)
    monkeypatch.setattr(rlo, "HOVER_CHECK", hover is not False)
    if hover:
        monkeypatch.setattr(dp, "lens_in_hand", lambda ctx_, grab, still_since_ns=None: ([0.0, 0.065, -0.105], None))
        monkeypatch.setattr(rp, "_sight_in_view", lambda *a: None)
    if not one_motion:
        monkeypatch.setattr(
            rlo, "grip_ahead", lambda ctx_, cfg_, eyes, q, quat, room=None: (*rlo.plan_lift(ctx_, cfg_, q, quat), None)
        )
    monkeypatch.setattr(rp, "way_down", trp._way_down([], lambda tilt, tip: True))
    monkeypatch.setattr(rp, "walk_or_turn", _walk_or_turn)
    # the arm held on the button 32 mm above the stroke's end, the way up back along it
    monkeypatch.setattr(
        dp, "rise_back_up", rise or (lambda chain_, stroke, q, join_above_m=None: [list(q), list(stroke.q0)])
    )
    held_pad = (BUTTON[0], BUTTON[1], BUTTON[2] - 0.006)

    def hold(ctx_, cfg_, runner_, stroke, top_z, seen, contact=None):
        rec.events.append("hold")
        got = None if before_hold is None else before_hold(ctx_, cfg_, runner_, stroke, top_z, contact)
        seen.update(held_joints=[float(v) + 0.002 for v in stroke.legs[-1][1][-1]], touch_xyz=held_pad)
        if met is not None:
            seen["met_z"] = met
        if isinstance(got, dp.DepthPress):
            return got
        return dp.DepthPress(free=True, contact=True, felt=True, judged=False, press_n=15.0)

    monkeypatch.setattr(dp, "compliant_hold", hold)
    if not spot_before:
        monkeypatch.setattr(rlo, "choose_spot_before_press", lambda *a, **k: None)
    choose = rlo._choose_spot

    def stop_after_lift(*a, **k):
        rec.events.append("spot-stop")
        if at_spot_stop is not None:
            at_spot_stop()
        return choose(*a, **k)

    monkeypatch.setattr(rlo, "_choose_spot", stop_after_lift)

    tops = list(top) if isinstance(top, list | tuple) else [top]

    class R(Runner):
        def run(self, legs, execute, lookahead=None):
            names = [lg.name for lg in legs]
            # the fingers read at the lift's top only while the arm stands there, or as the lift flies merged with
            # the carry (reach_lid_off.LiftSlip, since 2026-12-04): on its way up and after it, wherever it stopped.
            # Each lift's own of `top`, taken at its first reading (a lift refused before it flew reads nothing)
            merged = "lid:lift" in names and "lid:carry" in names
            held["top"], held["lifting"] = None, merged
            for lg in legs:
                rec.events.append(lg.name)
                rec.legs[lg.name] = lg
            sent = len(getattr(self.client, "gains_sent", []))
            out = super().run(legs, execute, lookahead)
            rec.runs.append((names, getattr(self.client, "gains_sent", [])[sent:]))
            if not merged and any(r.leg_name == "lid:lift" and r.ok for r in out):
                held["lifting"] = True
            return out

    runner = R(ctx.client, log_dir=tmp_path)
    queue = list(aims)

    def aim(node, watcher, yaw, lid_z, prior_xy, runner_, tag, min_hits=None, **kw):
        rec.events.append("aim:" + tag)
        rec.aim_hits.append((tag, min_hits))
        rec.aims.append((tag, lid_z, tuple(prior_xy), kw))
        got = queue.pop(0) if queue else None
        if got is None:
            return None, "no circle", None, None
        return (got[0], 0.0), "3/3 frames", got[1], got[0]

    monkeypatch.setattr(rp, "_aim", aim)
    closes = list(knuckle) if isinstance(knuckle, list | tuple) else [knuckle]
    # the fingers as press_demo's press:close left them before the run: shut on nothing
    held = {"on": True, "reads": AIR, "top": None, "reading": False, "lifting": False}

    def gripper_cmd(pos):
        if pos is None and held["reading"] and held["top"] is None and held["lifting"]:  # this lift's first reading
            at = tops.pop(0) if len(tops) > 1 else tops[0]
            held["top"] = list(at) if isinstance(at, list | tuple) else ["close" if at is None else at]
        if pos is None and held["top"] is not None and held["reading"]:  # at the lift's top, or on its way up
            got = held["top"].pop(0) if len(held["top"]) > 1 else held["top"][0]
            got = held["reads"] if got == "close" else got  # (as the close left them)
            return got is not None, 0.0 if got is None else got, False
        if pos is None:  # query only
            return True, (AIR if slipped else held["reads"]) if held["on"] else 0.0, False
        held["on"] = pos > 0.5
        if held["on"]:
            held["reads"] = closes.pop(0) if len(closes) > 1 else closes[0]
        return True, held["reads"] if held["on"] else 0.0, False

    ctx.client.gripper_cmd = gripper_cmd
    reading = ctx.client.knuckle_after

    def knuckle_after(after, timeout_s):
        # the knuckle read at the lift's top or on its way up (fingers_at_rest, LiftSlip) is `top`'s; a query of
        # the fingers anywhere else (the table's, before a press once more) is as the close left them, or `slipped`
        held["reading"] = True
        try:
            return reading(after, timeout_s)
        finally:
            held["reading"] = False

    ctx.client.knuckle_after = knuckle_after
    ctx.client.lets_go = []
    ctx.client.release = lambda: ctx.client.lets_go.append(len(ctx.client.executed)) or True
    if ends:
        trp._goal_ends(ctx, monkeypatch, ends)
    flies = ctx.client.execute

    def execute(traj_, speed, guard=None, while_running=None, stop_when=None, gains=None):
        # the fake polls a stop_when once, at half way; the real client from the motion's first moment on (~20 Hz):
        # so at its start first (here just before the fake counts the goal sent). Stopped there, the driver holds
        # where the motion began (a slip seen as the lift begins: reach_lid_off.LiftSlip)
        stopped = stop_when is not None and bool(stop_when(0.0))
        if stopped:
            watched = {"message": "stopped part-way: what it was watching for happened", "progress": 0.0}
            ctx.client.exec_script.insert(0, ("stopped", watched))
        out = flies(traj_, speed, guard=guard, while_running=while_running, stop_when=stop_when, gains=gains)
        if stopped:
            ctx.client.live = [float(v) for v in traj_.points[0].positions]
        return out

    monkeypatch.setattr(ctx.client, "execute", execute)
    fix = SimpleNamespace(
        pose=ContainerPose(xyz=(BUTTON[0], BUTTON[1], BUTTON[2] - 0.121), yaw=0.0),
        top_xyz=BUTTON,
        table_points=scene,
        table_z_scene=BUTTON[2] - 0.121,
        microwave=microwave,
    )
    if spot_before:
        ctx.cpose = fix.pose  # press_demo.main's: the box every plan from here is built around
    locator = SimpleNamespace(
        prime=lambda: None,
        locate=lambda s: (rec.events.append("scene"), fix)[1],
    )
    args = SimpleNamespace(execute=True, press_only=press_only, depth_press=True, compliant=True, check_open=check_open)
    watcher = SimpleNamespace(table_z=BUTTON[2] - 0.121)
    if hover:
        watcher.grab = SimpleNamespace(k=np.eye(3), color=np.zeros((400, 640, 3), np.uint8), dist=None)
    code = rp.run_reach_press(None, ctx, cfg, runner, watcher, args, fix, locator)
    rows = []
    for f in sorted(tmp_path.glob("run-*.jsonl")):
        rows += [json.loads(line) for line in open(f)]
    return code, rec, chain, rows


WAY_IN = ["reach:re-aim", "reach:slide-in", "depth:turn", "depth:press"]
BACK = ["depth:rise", "depth:turn-back", "reach:slide-out"]
GRIP = ["grip:open", "reach:re-aim", "reach:slide-in", "depth:turn", "grip:approach", "grip:down"]
# ... flown as two (GRIP_TOUCH): the way in to over the knob, then its last stretch from rest, watched (grip_down)
GRIP_RUNS = [GRIP[:-1], GRIP[-1:]]
CLOSE = ["grip:close", "lid:lift", "lid:clear"]
CARRY = ["lid:carry", "place:down", "place:touch"]
# ... flown as one, CLOSE + CARRY, where the carry was planned ahead (SLIP_CHECK: the fingers read on the way up,
# since 2026-12-04); where it was not, as two: the close and the lift, the fingers read at its top, then the clear
LIFTED, CLEAR = CLOSE[:2], CLOSE[2:]
HOME = ["place:open", "place:retreat", "home"]
# ... flown as two: the release riding the retreat, then home, slow, under MEDIUM (core.as_home)
RELEASED, HOMED = ["place:open", "place:retreat"], ["home"]


def _executions(rec):
    """Each runner.run's legs with the gains of every execution it sent."""
    return [(names, gains) for names, gains in rec.runs]


class _Video:
    """camera_video.CameraVideo's stand-in: what the run says on it, and when."""

    def __init__(self, sources, out_dir, rec=None, ctx=None):
        self.sources, self.out_dir, self.rec, self.ctx = [n for n, _g in sources], out_dir, rec, ctx
        self.said, self.started, self.finished, self.stopped = [], None, None, None
        self.apart = None  # whether the run had it written by a process of its own (camera_video.write_apart)

    def start(self):
        self.started = list(self.rec.events)
        return self

    def mark(self, text):
        self.said.append(text)

    def overlay(self, name, uv, text=""):
        self.said.append("overlay %s" % name)

    def finish(self, caption=None, apart=False):
        self.finished = (caption, len(self.ctx.client.lets_go))
        self.apart = apart
        return "/captures/lid-video-x.mp4"

    def stop(self):
        self.stopped = len(self.ctx.client.lets_go)


def _videoed(ctx, monkeypatch):
    """A full run that records the lid video, as a run off the robot's tests
    does not: the video made for it (reach_press._reach_press's) kept."""
    from box_opening.perception import camera_video

    made = []
    monkeypatch.setenv("BOX_OPENING_VIDEO", "1")

    def make(sources, out_dir):
        made.append(_Video(sources, out_dir, made_rec[0], ctx))
        return made[-1]

    made_rec = [None]
    monkeypatch.setattr(camera_video, "CameraVideo", make)
    return made, made_rec


def test_a_full_run_records_both_cameras_from_the_grip_on_says_each_step_and_writes_it_at_the_end(
    ctx, monkeypatch, tmp_path, capsys
):
    """Owner 2026-10-29: "create a video of what the wrist and scene cameras
    see during the lid placement so i can see too". A full --execute run
    makes it of the wrist and the scene cameras; it starts after the press,
    as the grip's way down begins; its caption says each step; the end is
    its last picture, and the console says where the file is."""
    made, made_rec = _videoed(ctx, monkeypatch)
    real = _Rec

    def rec_kept():
        r = real()
        made_rec[0] = r
        return r

    monkeypatch.setattr(sys.modules[__name__], "_Rec", rec_kept)
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 0
    (v,) = made
    assert v.sources == ["wrist", "scene"]
    assert "hold" in v.started and "grip:open" not in v.started  # after the press, before the grip
    steps = [t.split(" ")[0].rstrip(":") for t in v.said if not t.startswith("overlay")]
    assert (
        steps == ["GRIP", "CLOSE", "RELEASE"]
        and "then ONE MOTION: LIFT (the fingers read on the way), CLEAR, CARRY to" in v.said[1]
    )
    assert v.finished[0] == "the end: the lid set down, the arm home"
    assert v.apart is False  # a run by hand writes it itself, as before (_video_apart: the engine's run does not)
    assert "VIDEO: what the wrist and scene cameras saw from the grip on: /captures/lid-video-x.mp4" in (
        capsys.readouterr().out
    )


def test_the_runs_end_never_waits_for_its_video_to_be_written(tmp_path, monkeypatch, capsys):
    """2026-11-30 17:55: the lid back on the box and the arm home (put_lid_back), the run said its STOP at
    17:56:44.022, then wrote its lid video itself, here (_finish_video): OpenCV's writer, the image having
    no ffmpeg, 15.5 ms a picture on the robot, 8.4 s for its 540. Nothing reached the engine meanwhile;
    the owner pressed Cancel at 17:56:49.935 with 383 written, and the goal ended cancelled at step 7, not
    lid_put_back. The engine's run (it is handed its budget) hands its pictures to a process of its own
    and goes on at once: the writing in the run's own process, were it done there, takes the robot's 8.4 s
    here. A run by hand writes it itself, as before: its container can end with it."""
    import time

    import cv2

    from box_opening.perception import camera_video as cvid

    def as_on_the_robot(frames, fps, path, deadline=None):
        time.sleep(8.4)  # 540 pictures at 15.5 ms
        return path

    assert not rlo._video_apart({}) and rlo._video_apart({rlo.RUN_BUDGET_ENV: '{"s": 100.0}'})
    monkeypatch.setenv(rlo.RUN_BUDGET_ENV, json.dumps({"s": 100.0, "from": time.monotonic(), "go": False}))
    monkeypatch.setattr(cvid, "_ffmpeg", lambda *a, **k: None)  # the image has none
    monkeypatch.setattr(cvid, "_opencv", as_on_the_robot)
    cam = SimpleNamespace(color=np.full((400, 640, 3), 90, np.uint8), color_stamp=1)
    v = cvid.CameraVideo([("wrist", cam), ("scene", cam)], tmp_path)
    v._t0, v._when = time.monotonic() - 53.0, "20261130-175551"
    ok, jpg = cv2.imencode(".jpg", np.full((cvid.CAPTION_H + cvid.PANEL_H, 2 * cvid.PANEL_W, 3), 90, np.uint8))
    v.frames = [(i / 10.0, jpg.tobytes()) for i in range(30)]  # (the run's were 540: these are written for real)
    t0 = time.monotonic()
    rlo._finish_video(v, "the end: exit 1")
    assert time.monotonic() - t0 < 1.0
    out = capsys.readouterr().out
    said = "VIDEO: what the wrist and scene cameras saw from the grip on, handed in "
    assert said in out and "to process %d, which writes it as the run ends: %s" % (v.writer.pid, v.path) in out
    assert v.writer.wait(60) == 0 and v.path.exists()  # (the test waits for the writer; the run does not)


def test_a_ctrl_c_with_the_lid_in_the_fingers_lets_go_first_and_writes_no_video(ctx, monkeypatch, tmp_path):
    """Review on #23 (REVIEW_RULES C1): a cancel (the engine's Ctrl+C) must
    end at once. The arm lets go first, as before; the video's sampling
    stops and nothing is encoded (seconds of ffmpeg before the cancelled
    result). Any other way out still writes it, with how the run stopped."""
    made, made_rec = _videoed(ctx, monkeypatch)
    real = _Rec

    def rec_kept():
        r = real()
        made_rec[0] = r
        return r

    def ctrl_c():
        raise KeyboardInterrupt

    monkeypatch.setattr(sys.modules[__name__], "_Rec", rec_kept)
    with pytest.raises(KeyboardInterrupt):
        _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], at_spot_stop=ctrl_c, one_motion=False)
    (v,) = made
    assert v.finished is None and v.stopped is not None and v.stopped >= 1  # let go, then sampling stopped
    made.clear()

    def stop_line():
        raise SystemExit(1)

    with pytest.raises(SystemExit):
        _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], at_spot_stop=stop_line, one_motion=False)
    (v,) = made
    caption, lets_go = v.finished
    assert caption == "stopped: SystemExit" and lets_go >= 1  # the arm let go before the video was written


def test_a_knob_up_after_the_press_is_gripped_lifted_carried_set_down_and_the_arm_goes_home(
    ctx, monkeypatch, tmp_path, capsys
):
    """The full run: the way in, the hold, the way back to the look pose
    (the rise and the way down backwards), the look, then the grip's way
    down with the fingers opening on it; the close, then the lift, the
    clear, the carry and the set-down in one motion, the fingers read on
    the way up (SLIP_CHECK; owner 2026-10-29: "seemlesly grab the lid and
    move it to the safe location without stopping or interuptions", and
    2026-12-04: no stop at the lift's top); the release, the retreat and
    home — five executions after the look's, every one RIGID and unguarded. The lid's
    spot, its carry and home after the set-down all planned while the hand
    came down to the knob, on the room judged while the press flew: no
    spot look, no plan at rest."""
    modes = []
    real_execute = ctx.client.execute
    monkeypatch.setattr(
        ctx.client, "execute", lambda *a, **k: (modes.append(ctx.client.compliant), real_execute(*a, **k))[1]
    )
    code, rec, chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    runs = _executions(rec)
    assert [names for names, _g in runs] == [
        ["reach:look"],
        WAY_IN,
        BACK,
        *GRIP_RUNS,
        CLOSE + CARRY,
        RELEASED,
        HOMED,
    ]
    # one goal each, every one under the run's one gains spec: the clear to the set-down one execution; the
    # release rides the retreat (sent, not waited on); home after it flies under MEDIUM, as every home with no
    # body model does (core.as_home)
    for names, gains in runs[1:-1]:
        assert gains == [dp.COMPLIANT_GAINS], names
    assert runs[-1] == (HOMED, [GAINS_MEDIUM]) and rec.legs["home"].speed == HOME_NO_BODY_SPEED
    assert modes == [True] * 8 and rec.legs["place:open"].defer_join
    # the fingers read on the way up, in the grip band: said once the one motion has flown, and the grip
    # said held only then
    order = [r["leg"] for r in rows]
    (top,) = (r for r in rows if r["leg"] == "lift_top")
    assert (top["knuckle"], top["held"], top["on_the_way"], top["band"]) == (KNOB_ON, True, True, [0.3, 0.55])
    assert order.index("lid:lift") < order.index("lid:clear") < order.index("lift_top")
    assert order.index("lift_top") < order.index("reach_grip_result")
    assert all(lg.guard is None for lg in rec.legs.values() if lg.kind.value == "motion")
    # the carry and home after the set-down planned once each, while the grip's way in to over the knob flew (the
    # record then ended with its legs), never while its watched last stretch did; home before that from the look
    # pose while the way back flew, for a stop there
    planned = {name: at for name, at in rec.plans}
    gripping = rec.events.index("grip:down")
    assert planned["lid:carry"] == planned["home"] == gripping
    assert [name for name, _at in rec.plans].count("lid:carry") == 1
    assert [at for name, at in rec.plans if name == "home"] == [rec.events.index("aim:reach-after"), gripping]
    # the spot chosen ahead, said before the close: on the table the scene camera measured, where it reads clear
    legs = [r["leg"] for r in rows]
    assert legs.index("reach_grip") < legs.index("lid_spot") < legs.index("reach_grip_result")
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert (spot["tier"], spot["mapped"], spot["chosen"]) == ("clear", True, "ahead, with the scene camera")
    assert spot["table"]["off_table"] == 0 and spot["table"]["z"] == pytest.approx(TABLE_Z, abs=1e-4)
    # no room judged while the press flew (since 2026-12-03 the spot is chosen before it, or here); the
    # spots whose reach was judged, their IK's time; the lookahead's overrun (None: this client says
    # nothing of what it sent)
    assert spot["room_s"] is None and spot["room_wait_s"] is None and spot["pooled"] is None
    assert spot["spot_checks"] >= 1 and spot["spot_ik_s"] >= 0.0 and spot["host_stood_s"] is None
    # the retreat flown from where the arm stood at the release, held at its start; home as planned ahead
    (back,) = (r for r in rows if r["leg"] == "retreat_from_live")
    assert (back["home_ahead"], back["home_flies"], back["hold_s"]) == (True, True, rlo.RETREAT_HOLD_S)
    assert rec.legs["place:retreat"].start_hold_s == rlo.RETREAT_HOLD_S
    assert spot["xyz"] == pytest.approx(list(ctx.lid_drop.xyz), abs=1e-4)
    hover = rec.legs["lid:carry"].target[1]
    assert hover[:2] == pytest.approx(list(ctx.lid_drop.xyz[:2]))
    assert ctx.lid_at is ctx.lid_drop  # the placed lid is in every world after the release
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert (knob["press"], knob["popped"], knob["looks"], knob["knob_up_mm"]) == (1, True, 1, 9.0)
    # the grip goes by the lid GRIP_LID_ABOVE_HELD_M above where the hold
    # held the pads (6 mm below the top), whatever the top
    (grip,) = (r for r in rows if r["leg"] == "reach_grip")
    lid = BUTTON[2] - 0.006 + rlo.GRIP_LID_ABOVE_HELD_M
    assert grip["lid_z"] == pytest.approx(lid) and grip["pads_z"] == pytest.approx(lid - rlo.GRIP_BELOW_LID_M)
    out = capsys.readouterr().out
    assert (
        "CLOSE, then ONE MOTION: lid:lift, lid:clear, lid:carry, place:down, place:touch — 40 mm straight up, the "
        "fingers read on the way up" in out
    )
    assert "LID GRIPPED" in out and out.rstrip().endswith("arm home")
    assert ctx.client.lets_go == []  # nothing stopped: nothing let go


def test_with_the_free_air_in_position_the_arm_stands_while_the_springs_come_in_and_the_press_is_as_ever(
    ctx, monkeypatch, tmp_path
):
    """BOX_OPENING_AIR_CONTROL=position (owner 2026-11-16, the arm "a little floppy" on its way to the button:
    "do 1 and 3"): the look and the way in's free-air lines fly in position control, slower and eased; the
    arm then stands at the stroke's start, the driver is put in its joint impedance there and its spring
    waited in; and the stroke, the hold and everything after fly on the spring exactly as they did."""
    from box_opening.constants import AIR_ACCEL, AIR_DECEL, AIR_LINE_SPEED, AIR_LOOK_SPEED, AIR_SWITCH_S

    monkeypatch.setenv("BOX_OPENING_AIR_CONTROL", "position")
    waits = []
    monkeypatch.setattr(rp.time, "sleep", lambda s: waits.append(s))
    modes = []
    real_execute = ctx.client.execute
    monkeypatch.setattr(
        ctx.client, "execute", lambda *a, **k: (modes.append(ctx.client.compliant), real_execute(*a, **k))[1]
    )
    ways, real_fly = [], rp.fly_way_in

    def fly(ctx_, runner, legs, stroke, top_z, lookahead=None):
        ways.append({lg.name: lg for lg in legs})  # the press's own legs (the grip's way down has their names too)
        return real_fly(ctx_, runner, legs, stroke, top_z, lookahead)

    monkeypatch.setattr(rp, "fly_way_in", fly)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 0
    runs = _executions(rec)
    air, stroke = WAY_IN[:-1], WAY_IN[-1:]
    (way_in,) = ways
    # the run as it was, but for the way in: two executions where it was one
    assert [names for names, _g in runs] == [
        ["reach:look"],
        air,
        stroke,
        BACK,
        *GRIP_RUNS,
        CLOSE + CARRY,
        RELEASED,
        HOMED,
    ]
    assert rec.events[: 2 + len(WAY_IN)] == ["reach:look", "aim:reach-aim", *WAY_IN]
    # in position: the look, and the free air of the way in. On the spring: the stroke and all after it
    assert modes[:3] == [False, False, True] and all(modes[3:])
    assert runs[1][1] == [None] and runs[2][1] == [dp.COMPLIANT_GAINS]
    for names, gains in runs[3:-1]:
        assert gains == [dp.COMPLIANT_GAINS], names
    look = rec.legs["reach:look"]
    assert (look.speed, look.compliant, look.gains, look.ease) == (AIR_LOOK_SPEED, False, None, (AIR_ACCEL, AIR_DECEL))
    for name in air:
        leg = way_in[name]
        assert (leg.compliant, leg.gains, leg.ease) == (False, None, (AIR_ACCEL, AIR_DECEL)), name
        assert leg.speed == AIR_LINE_SPEED and not leg.fold and leg.guard is None
    press = way_in["depth:press"]
    assert (press.compliant, press.gains, press.ease) == (None, dp.COMPLIANT_GAINS, None)
    # the grip's way down to the knob stays one motion on the spring (its lines have the same names)
    assert all(rec.legs[name].compliant is None and rec.legs[name].gains == dp.COMPLIANT_GAINS for name in air)
    # between them: stood still, the driver's impedance entered where the arm stands, its fade-in waited
    legs = [r["leg"] for r in rows]
    (switch,) = (r for r in rows if r["leg"] == "air_switch")
    assert switch["primed"] is True and switch["wait_s"] == AIR_SWITCH_S and waits.count(AIR_SWITCH_S) == 1
    assert switch["tries"] == 1 and rp.AIR_PRIME_RETRY_S not in waits  # sent at the first ask: no second
    assert legs.index("depth:turn") < legs.index("air_switch") < legs.index("depth:press")
    assert ctx.client.primes == [None]  # that one hold, of the joints it reads then; none at the run's start
    # the press is watched as an execution of its own, and its flight is the stroke's
    (flight,) = (r for r in rows if r["leg"] == "reach_way_in_flight")
    assert flight["legs"] == stroke


def test_in_position_a_free_air_part_that_stops_brings_no_spring_and_no_stroke(ctx, monkeypatch, tmp_path):
    monkeypatch.setenv("BOX_OPENING_AIR_CONTROL", "position")
    monkeypatch.setattr(rp.time, "sleep", lambda s: None)
    # the second goal sent is the way in's free air: it stops part way
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], ends={2: ("failed", {"error": "the driver stopped it"})}
    )
    assert code == 1
    assert [names for names, _g in _executions(rec)][:2] == [["reach:look"], WAY_IN[:-1]]
    assert "depth:press" not in rec.events and not [r for r in rows if r["leg"] == "air_switch"]
    assert ctx.client.primes == []


def _hosting(ctx, monkeypatch):
    """Whether each execution the fake client is sent hosts planning (execute's while_running), in order."""
    hosted = []
    real_execute = ctx.client.execute

    def execute(traj, speed, guard=None, while_running=None, stop_when=None, gains=None):
        hosted.append(while_running is not None)
        return real_execute(traj, speed, guard=guard, while_running=while_running, stop_when=stop_when, gains=gains)

    monkeypatch.setattr(ctx.client, "execute", execute)
    return hosted


@pytest.mark.parametrize("air", ["impedance", "position"])
def test_a_stroke_flown_on_its_own_hosts_no_planning_and_the_way_home_is_planned_after_the_hold(
    ctx, monkeypatch, tmp_path, capsys, air
):
    """--press-only plans its way home while the way in flies (reach_press._fly_way_in: the runner's
    lookahead), and the client runs what an execution hosts before it first polls that execution's
    stop_when. As one motion (flown 2026-11-12) that is at the re-aim's start, seconds before the stroke.
    With the free air in position the stroke is an execution of its own, and the planning hosted there
    left the press's contact watch unpolled for as long as the planner took, the pads on their way down to
    the lid (review 2026-11-16). There the stroke hosts nothing: the way home is planned after the hold —
    up off the button, then home from over the box. (2026-12-07: the look itself hosts the look's lookahead
    since 5b8536a (owner 2026-12-04, all speed-ups: the sight and the way in judged plan-free while the arm flies
    to the look pose, reach_press.look_ahead); no contact is watched there, and after it the hosting is as
    before.)"""
    monkeypatch.setenv("BOX_OPENING_AIR_CONTROL", air)
    monkeypatch.setattr(rp.time, "sleep", lambda s: None)
    hosted = _hosting(ctx, monkeypatch)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4)], press_only=True)
    assert code == 0
    # each execution with the legs of the runner.run that sent it
    flown = [names for names, gains in _executions(rec) for _goal in gains]
    assert len(flown) == len(hosted)
    # the look hosts its lookahead only where LOOK_AHEAD is on (off since the safety review of 2026-12-07: its
    # solves never asked for a cancel)
    assert flown[0] == ["reach:look"] and hosted[0] is rp.LOOK_AHEAD
    flown, hosted = flown[1:], hosted[1:]
    held = rec.events.index("hold")
    (home_planned,) = (at for name, at in rec.plans if name == "home")
    (way_out,) = (r for r in rows if r["leg"] == "reach_way_out")
    if air == "impedance":
        # as flown: the one motion hosts it, and the way home is in hand at the hold
        assert [names for names, h in zip(flown, hosted, strict=True) if h] == [WAY_IN]
        assert home_planned <= held and way_out["planned"] is True
        return
    assert flown[:2] == [WAY_IN[:-1], WAY_IN[-1:]]
    assert not any(hosted)  # the stroke's execution least of all: its watch is polled from its first sample
    assert home_planned > held and way_out["planned"] is False
    assert rec.events[held:] == ["hold", "depth:rise", "depth:clear", "home"]
    out = capsys.readouterr().out
    assert "no way home was planned while the way in flew (the stroke flew on its own" in out
    assert "the lookahead plan failed" not in out  # none was asked for: nothing failed


@pytest.mark.parametrize("press_only", [False, True], ids=["the full run", "the press alone"])
@pytest.mark.parametrize("home_refusals", [0, 2], ids=["home", "home refused"])
def test_in_position_a_stroke_that_does_not_start_leaves_from_over_the_box_the_clear_first(
    ctx, monkeypatch, tmp_path, capsys, press_only, home_refusals
):
    """As one motion, "the way in did not start" could only mean the arm still stood at the look pose, and
    home is planned straight from there. With the free air in position that air has flown when the
    stroke's own execution is turned down (the driver, the client's gates, the runner's): the hand stands
    turned down at the stroke's start, 35-60 mm over the lid (review 2026-11-16). It leaves as every other
    stop over the box does: up and back clear of the box first, then home — and says the stroke did not
    start, nothing pressed. An arm that then does not get home is said to hold, never left as a stop a
    retry may follow."""
    monkeypatch.setenv("BOX_OPENING_AIR_CONTROL", "position")
    monkeypatch.setattr(rp.time, "sleep", lambda s: None)
    # the goals sent: the look, the way in's free air, then the stroke, which the driver turns down
    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0)],
        press_only=press_only,
        ends={3: trp.REJECTED},
        home_refusals=home_refusals,
    )
    assert code == 1
    after = ["depth:clear", "home"] if not home_refusals else ["depth:clear", "reach:back-off"]
    assert rec.events == ["reach:look", "aim:reach-aim", *WAY_IN, *after]
    turned = list(rec.legs["depth:turn"].traj.points[-1].positions)
    assert list(rec.legs["depth:clear"].traj.points[0].positions) == pytest.approx(turned)  # from the stroke's start
    assert ctx.client.primes == [None] and "hold" not in rec.events  # the spring came in; nothing was pressed
    out = capsys.readouterr().out
    assert "the way in did not start" not in out
    said = "STOP: the press stroke did not start (goal rejected by the driver) — nothing was pressed"
    assert said + " — returning home" in out
    last = [line for line in out.splitlines() if "STOP" in line][-1]  # what the node reads the run's end from
    if home_refusals:
        assert "the arm did not get home — it holds" in last
        assert ctx.client.lets_go == [len(ctx.client.executed)]  # let go where it stands, after its last goal
    else:
        assert "nothing was pressed" in last and "holds" not in last
        assert ctx.client.lets_go == []


@pytest.mark.parametrize("press_only", [False, True], ids=["the full run", "the press alone"])
def test_in_position_a_spring_the_driver_was_not_asked_for_flies_no_stroke_and_the_arm_goes_home(
    ctx, monkeypatch, tmp_path, capsys, press_only
):
    """The stroke flies on the driver's joint impedance, entered at rest at its start by the hold
    client.prime_compliant sends. Where that hold did not go out (no fresh /joint_states, the driver's
    action server not answering) the stroke flew all the same, the first impedance goal after a position
    one, on a spring still fading in: behind its reference, which the contact watch reads as a box met
    early (review 2026-11-16). It is asked for once more after AIR_PRIME_RETRY_S; still not sent, no stroke
    is flown: nothing pressed, said for what it is, and the arm goes home from over the box."""
    from box_opening.constants import AIR_SWITCH_S

    monkeypatch.setenv("BOX_OPENING_AIR_CONTROL", "position")
    waits = []
    monkeypatch.setattr(rp.time, "sleep", lambda s: waits.append(s))
    asked = []  # each ask: how many goals had gone out by then
    monkeypatch.setattr(ctx.client, "prime_compliant", lambda q=None: asked.append(len(ctx.client.executed)) or False)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], press_only=press_only)
    assert code == 1
    assert asked == [2, 2]  # twice, the look and the free air flown, nothing sent between
    assert waits.count(rp.AIR_PRIME_RETRY_S) == 1 and AIR_SWITCH_S not in waits  # no spring to wait in
    # no stroke: its legs never reached the runner, and nothing was held on the button
    assert rec.events == ["reach:look", "aim:reach-aim", *WAY_IN[:-1], "depth:clear", "home"]
    (switch,) = (r for r in rows if r["leg"] == "air_switch")
    assert (switch["primed"], switch["tries"], switch["wait_s"]) == (False, 2, 0.0)
    assert not [r for r in rows if r["leg"] in ("reach_way_in_flight", "press_refused")]
    out = capsys.readouterr().out
    assert "the way in did not start" not in out
    last = [line for line in out.splitlines() if "STOP" in line][-1]  # what the node reads the run's end from
    assert "STOP: the press stroke did not start (the driver did not enter its joint impedance" in last
    assert "nothing was pressed" in last and "holds" not in last
    assert ctx.client.lets_go == []  # home: nothing let go


def test_in_position_a_spring_not_asked_for_at_first_is_asked_for_once_more_and_the_press_flies(
    ctx, monkeypatch, tmp_path
):
    """A hiccup of the joint stream or of the driver's action server at the one moment the hold is sent
    does not cost the run: asked once more after AIR_PRIME_RETRY_S, sent, its fade-in waited as ever, and
    the press and all after it fly as they do."""
    from box_opening.constants import AIR_SWITCH_S

    monkeypatch.setenv("BOX_OPENING_AIR_CONTROL", "position")
    waits = []
    monkeypatch.setattr(rp.time, "sleep", lambda s: waits.append(s))
    answers = [False, True]
    monkeypatch.setattr(ctx.client, "prime_compliant", lambda q=None: answers.pop(0))
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 0 and answers == []
    assert [names for names, _g in _executions(rec)][:3] == [["reach:look"], WAY_IN[:-1], WAY_IN[-1:]]
    (switch,) = (r for r in rows if r["leg"] == "air_switch")
    assert (switch["primed"], switch["tries"], switch["wait_s"]) == (True, 2, AIR_SWITCH_S)
    # the wait before the second ask, then the spring's fade-in, in that order, each once
    assert [s for s in waits if s in (rp.AIR_PRIME_RETRY_S, AIR_SWITCH_S)] == [rp.AIR_PRIME_RETRY_S, AIR_SWITCH_S]


def test_in_position_a_free_air_part_that_does_not_start_still_goes_home_from_the_look_pose(
    ctx, monkeypatch, tmp_path, capsys
):
    """The free air's own execution turned down: nothing moved, the arm stands at the look pose, and home
    is planned from there as it always was — no clear, which is for a hand over the box."""
    monkeypatch.setenv("BOX_OPENING_AIR_CONTROL", "position")
    monkeypatch.setattr(rp.time, "sleep", lambda s: None)
    code, rec, _chain, _rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], ends={2: trp.REJECTED}
    )
    assert code == 1
    assert rec.events == ["reach:look", "aim:reach-aim", *WAY_IN[:-1], "home"]
    assert ctx.client.primes == [] and ctx.client.lets_go == []
    assert (
        "STOP: the way in did not start (goal rejected by the driver) — nothing was pressed" in capsys.readouterr().out
    )


def test_where_nothing_was_planned_ahead_the_lift_flies_alone_and_the_spot_is_looked_at_after_it(
    ctx, monkeypatch, tmp_path, capsys
):
    """No spot whose carry and home both plan found while the hand came
    down to the knob (here: none looked for): as before, the close, the
    lift and the clear, then the lid's one stop, the spot look; the carry
    and the set-down; the release, the retreat and home — six executions
    after the look's, every one unguarded and RIGID but home's, slow under
    MEDIUM (core.as_home)."""
    code, rec, chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], one_motion=False)
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        "spot-stop",
        *CARRY,
        *HOME,
    ]
    runs = _executions(rec)
    assert [names for names, _g in runs] == [
        ["reach:look"],
        WAY_IN,
        BACK,
        *GRIP_RUNS,
        LIFTED,
        CLEAR,
        CARRY,
        RELEASED,
        HOMED,
    ]
    # one goal each, every one under the run's one gains spec, home under its own
    for names, gains in runs[1:-1]:
        assert gains == [dp.COMPLIANT_GAINS], names
    assert runs[-1] == (HOMED, [GAINS_MEDIUM])
    assert all(lg.guard is None for lg in rec.legs.values() if lg.kind.value == "motion")
    # the carry planned while the lift and the clear flew (carry_ahead), before the spot look, and flown: the spot
    # chosen with the lid lifted is its own; home while the retreat flew, not while the set-down did (its watch
    # is polled from its first sample: test_the_set_down_hosts_no_planning_...)
    planned = {name: at for name, at in rec.plans}
    assert planned["lid:carry"] == rec.events.index("lid:clear") + 1 == rec.events.index("spot-stop")
    assert [name for name, _at in rec.plans].count("lid:carry") == 1
    assert planned["home"] == rec.events.index("place:retreat") + 1 == rec.events.index("home")
    # ... and from the look pose while the way back flew, for a stop there: unused, the lid coming off
    assert [at for name, at in rec.plans if name == "home"] == [rec.events.index("aim:reach-after"), planned["home"]]
    # nothing chose the lid's spot before the lift: it is chosen at the spot look, on the table the cameras measured
    assert [r["leg"] for r in rows].index("lid_spot") > [r["leg"] for r in rows].index("reach_grip_result")
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["tier"] == "clear" and spot["mapped"] is True
    assert spot["xyz"] == pytest.approx(list(ctx.lid_drop.xyz), abs=1e-4)
    hover = rec.legs["lid:carry"].target[1]
    assert hover[:2] == pytest.approx(list(ctx.lid_drop.xyz[:2]))
    assert ctx.lid_at is ctx.lid_drop  # the placed lid is in every world after the release
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert (knob["press"], knob["popped"], knob["looks"], knob["knob_up_mm"]) == (1, True, 1, 9.0)
    # the grip goes by the lid GRIP_LID_ABOVE_HELD_M above where the hold
    # held the pads (6 mm below the top), whatever the top
    (grip,) = (r for r in rows if r["leg"] == "reach_grip")
    lid = BUTTON[2] - 0.006 + rlo.GRIP_LID_ABOVE_HELD_M
    assert grip["lid_z"] == pytest.approx(lid) and grip["pads_z"] == pytest.approx(lid - rlo.GRIP_BELOW_LID_M)
    out = capsys.readouterr().out
    assert "LID GRIPPED" in out and out.rstrip().endswith("arm home")
    assert ctx.client.lets_go == []  # nothing stopped: nothing let go


@pytest.mark.parametrize("above", [0.040, None])
def test_a_press_whose_push_let_go_grips_where_its_pads_met_the_button_not_at_the_cameras_top(
    ctx, monkeypatch, tmp_path, capsys, above
):
    """2026-11-30 17:56 as the fake run has it: the press's watch met the button 40 mm over the cameras' top (every
    press since 2026-11-12 met its button 40-45 mm over it; that day's 50 mm leaves the fake arm's fixed hand no
    way down), the push slid and let the springs go (the hold not felt: no hold to go by), the look saw the knob
    up. The grip goes by where the press's pads met the button (met_top_z), not by the cameras' top, and its
    line says so; felt, the hold's lid as ever (above). A watch that met nothing: the cameras' top, as before."""

    def let_go(*_a):
        return dp.DepthPress(free=True, contact=False, felt=False, judged=False, press_n=2.0)

    met = None if above is None else BUTTON[2] + above
    code, _rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], before_hold=let_go, met=met
    )
    assert code == 0
    (grip,) = (r for r in rows if r["leg"] == "reach_grip")
    lid = BUTTON[2] if met is None else met - FINGERS_PAST_MODEL_M  # (the fake press hand: straight down)
    assert grip["lid_z"] == pytest.approx(lid) and grip["pads_z"] == pytest.approx(lid - rlo.GRIP_BELOW_LID_M)
    said = "" if met is None else ", where the pads' ends met the button, nothing held"
    assert grip["how"] == "the lid at %.3f (the press's top %.3f%s)" % (lid, BUTTON[2], said)
    out = capsys.readouterr().out
    assert "LID GRIPPED" in out and out.rstrip().endswith("arm home")


def test_a_lid_that_rose_with_its_knob_up_is_the_box_open_and_the_grip_follows_it_up(
    ctx, monkeypatch, tmp_path, capsys
):
    """2026-10-28 16:15:19: the press let the lid go and it rose 9.6 mm, the
    button 5.8 mm from where it was aimed, its knob 7.8 mm up — read as "the
    press moved the box" and the arm went home with the box open. A lid
    LID_POP_M higher with the button in place is the box open, and its knob
    up is something to hold: no press once more, and the grip goes by the
    lid where it now stands."""
    risen = (BUTTON[0] + 0.0058, BUTTON[1], BUTTON[2] - 0.0004 + 0.0096 + 0.0078)  # on the first aim's lid
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (risen, 7.8)])
    assert code == 0
    runs = _executions(rec)
    assert [names for names, _g in runs] == [
        ["reach:look"],
        WAY_IN,
        BACK,
        *GRIP_RUNS,
        CLOSE + CARRY,
        RELEASED,
        HOMED,
    ]  # pressed once
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert (knob["popped"], knob["lid_rose"], knob["knob_up_mm"], knob["stop"]) == (True, True, 7.8, None)
    assert knob["lid_dz_mm"] == pytest.approx(9.6)
    (grip,) = (r for r in rows if r["leg"] == "reach_grip")
    assert grip["lid_z"] == pytest.approx(
        BUTTON[2] - 0.006 + rlo.GRIP_LID_ABOVE_HELD_M + 0.0096
    )  # the held-pads lid raised by the rise
    out = capsys.readouterr().out
    assert "knob UP 7.8 mm, and its LID ROSE +10 mm — the box is open" in out and "LID GRIPPED" in out


@pytest.mark.parametrize(
    "knob_mm, dz, shift", [(-0.6, 0.0082, 0.0046), (0.9, 0.0094, 0.0030)], ids=["16:23:53", "16:15:52"]
)
def test_a_lid_that_rose_with_its_knob_flush_is_neither_gripped_nor_pressed_again_the_arm_goes_home(
    ctx, monkeypatch, tmp_path, capsys, knob_mm, dz, shift
):
    """2026-10-28 16:23:53: the press let the lid go and it rose 8.2 mm, the
    button 4.6 mm from where it was aimed, its knob -0.6 mm above it.
    Gripped as the box open, the fingers closed on air (0.768 against the
    band [0.30, 0.55]), opened, backed out and went home: a flush knob gives
    them nothing to hold — nor would 16:15:52's (the lid 9.4 mm up, the
    button 3.0 mm off, its knob 0.9). The look stops the run: home from the
    look pose, the fingers never opened, no press once more (a released lid
    is not pressed again), exit 1 — the record keeps the rise and says why."""
    risen = (BUTTON[0] + shift, BUTTON[1], BUTTON[2] - 0.0004 + dz + knob_mm / 1000)  # on the first aim's lid
    aims = [(BUTTON, 0.4), (risen, knob_mm), (risen, knob_mm)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, knuckle=AIR)
    assert code == 1
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *BACK,
        "aim:reach-after",
        "aim:reach-after",
        "home",
    ]
    assert ctx.client.gripper_sent == [] and ctx.client.lets_go == []
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert (knob["popped"], knob["lid_rose"], knob["knob_up_mm"], knob["looks"]) == (False, True, knob_mm, 2)
    assert knob["lid_dz_mm"] == pytest.approx(1000 * dz) and knob["shift_mm"] == pytest.approx(1000 * shift)
    assert knob["stop"].startswith("the lid rose %+.0f mm (released) but its knob is not up" % (1000 * dz))
    assert not [r for r in rows if r["leg"] in ("reach_grip", "reach_grip_result", "lid_spot")]
    out = capsys.readouterr().out
    assert "knob %.1f mm above the lid, and its LID ROSE %+.0f mm — the box is open" % (knob_mm, 1000 * dz) in out
    assert (
        "STOP: the lid rose %+.0f mm (released) but its knob is not up (%.1f mm above the lid) — the fingers have "
        "nothing to hold, so the lid is not taken off; the box is left open, and the next run would take it for "
        "shut and press it (its aim judges a box by its knob alone) — returning home" % (1000 * dz, knob_mm)
    ) in out
    assert "pressing once more" not in out and "GRIP" not in out


def test_a_lid_that_rose_at_the_press_once_more_with_its_knob_flush_stops_the_run_there(
    ctx, monkeypatch, tmp_path, capsys
):
    """Not up after the first press, its lid where it was: pressed once more
    (owner 2026-10-28). That press lets the lid go, its knob flush: the same
    stop — home from the look pose, nothing gripped."""
    risen = (BUTTON[0], BUTTON[1], BUTTON[2] + 0.0099)  # the lid +9.4 mm on the first aim's -0.4, its knob 0.9 above
    aims = [(BUTTON, 0.4), (BUTTON, 2.0), (BUTTON, 1.5), (risen, 0.9), (risen, 0.9)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 1
    press = [*WAY_IN, "hold", *BACK]
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *press,
        "aim:reach-after",
        "aim:reach-after",
        *press,
        "aim:reach-after",
        "aim:reach-after",
        "home",
    ]
    knobs = [(r["press"], r["popped"], r["lid_rose"], r["stop"] is None) for r in rows if r["leg"] == "reach_knob"]
    assert knobs == [(1, False, False, True), (2, False, True, False)]
    out = capsys.readouterr().out
    assert "pressing once more" in out and "STOP: the lid rose +9 mm (released) but its knob is not up" in out
    assert "pressed 2 times" not in out and ctx.client.gripper_sent == []


@pytest.mark.parametrize("off_mm", [-0.1, 0.0], ids=["just under", "at"])
def test_a_risen_lid_is_gripped_with_its_knob_up_as_a_shut_one_and_under_that_the_stop_says_not_up(
    ctx, monkeypatch, tmp_path, capsys, off_mm
):
    """On a risen lid the knob is up where it is on a shut one
    (press_demo.knob_is_up, KNOB_UP_MIN_MM or more): gripped. Just under,
    flush or partly up, it is not up: the stop, which says so with the
    reading."""
    from box_opening.tasks.press_demo import KNOB_UP_MIN_MM

    knob_mm, up = KNOB_UP_MIN_MM + off_mm, off_mm >= 0
    risen = (BUTTON[0], BUTTON[1], BUTTON[2] - 0.0004 + 0.009 + knob_mm / 1000)  # the lid +9 mm on the first aim's -0.4
    aims = [(BUTTON, 0.4), (risen, knob_mm)] + ([] if up else [(risen, knob_mm)])  # a knob not up is read twice
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert (code, knob["popped"], knob["lid_rose"], knob["stop"] is None) == (0 if up else 1, up, True, up)
    assert any(n.startswith("grip:") for n in rec.events) == up
    said = "STOP: the lid rose +9 mm (released) but its knob is not up (%.1f mm above the lid)" % knob_mm
    assert (said in capsys.readouterr().out) == (not up)


@pytest.mark.parametrize("dz", [-0.009, 0.040])
def test_a_lid_lower_or_far_higher_after_the_press_is_still_the_box_moved(ctx, monkeypatch, tmp_path, dz):
    """Lower than before the press, or higher than a released lid rises
    (LID_POP_M): the press moved the box — home, nothing gripped."""
    after = (BUTTON[0], BUTTON[1], BUTTON[2] - 0.0004 + dz + 0.0009)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (after, 0.9), (after, 0.9)])
    assert code == 1
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert (knob["popped"], knob["lid_rose"]) == (False, False)
    assert knob["stop"].startswith("the press moved the box: its lid")
    assert not any(n.startswith("grip:") for n in rec.events)


def test_a_knob_not_up_is_looked_at_again_then_pressed_once_more_and_its_lid_taken_off(
    ctx, monkeypatch, tmp_path, capsys
):
    """Not up after the press, nor at the look again: the same press once
    more from the look pose, its way in solved again from where the arm
    stands, the hold, the way back and the look; up — the lid comes off."""
    aims = [(BUTTON, 0.4), (BUTTON, 2.0), (BUTTON, 1.5), (UP, 8.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 0
    press = [*WAY_IN, "hold", *BACK]
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *press,
        "aim:reach-after",
        "aim:reach-after",
        *press,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    knobs = [(r["press"], r["popped"], r["looks"], r["knob_up_mm"]) for r in rows if r["leg"] == "reach_knob"]
    assert knobs == [(1, False, 2, 2.0), (2, True, 1, 8.0)]
    assert "pressing once more — the same press, from the look pose" in capsys.readouterr().out


def test_a_knob_still_not_up_after_the_second_press_sends_the_arm_home_with_nothing_gripped(
    ctx, monkeypatch, tmp_path, capsys
):
    aims = [(BUTTON, 0.4), (BUTTON, 2.0), (BUTTON, 1.5), (BUTTON, 2.8), (BUTTON, 2.5)]  # flush: under 3.0
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 1
    press = [*WAY_IN, "hold", *BACK]
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *press,
        "aim:reach-after",
        "aim:reach-after",
        *press,
        "aim:reach-after",
        "aim:reach-after",
        "home",
    ]
    out = capsys.readouterr().out
    assert "STOP: pressed 2 times and the knob is not up (2.8 mm above the lid) — the lid is not taken off" in out
    assert ctx.client.gripper_sent == []  # the fingers never opened


@pytest.mark.parametrize(
    "aims, presses",
    [
        ([(BUTTON, 0.4), (BUTTON, 2.0), (BUTTON, 4.2)], 1),  # the recheck reads 4.2: the highest decides
        ([(BUTTON, 0.4), (BUTTON, 5.6), (BUTTON, 5.1)], 1),
        ([(BUTTON, 0.4), (BUTTON, 2.0), (BUTTON, 1.5), (BUTTON, 3.0), (BUTTON, 2.5)], 2),  # 3.0 is not flush
    ],
    ids=["after the first press", "read twice in between", "after the second press"],
)
def test_a_knob_neither_flush_nor_up_after_a_press_is_not_pressed_again_but_gripped_as_an_open_boxs(
    ctx, monkeypatch, tmp_path, capsys, aims, presses
):
    """The wrist study of 2026-11-05 (I-Y2, H5): the tilted look reads
    popped knobs down to 5.0 mm, and in its physics study a second press on
    a popped knob latched the box again. After a press only a knob read
    flush (below press_demo.KNOB_SHUT_BELOW_MM) is pressed again; one read
    3.0 mm or more, but under KNOB_UP_MIN_MM, is gripped as an open box's."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 0
    press = [*WAY_IN, "hold", *BACK]
    looked = ["aim:reach-after", "aim:reach-after"]
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *(press + looked) * presses,
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    knobs = [(r["press"], r["popped"], r["call"]) for r in rows if r["leg"] == "reach_knob"]
    assert knobs == ([(1, False, "shut"), (2, False, "band")] if presses == 2 else [(1, False, "band")])
    want = max(v for _p, v in aims[-2:])
    assert "the knob is neither flush nor up (%.1f mm above the lid): not pressing it again" % want in (
        capsys.readouterr().out
    )


def test_a_knob_whose_height_the_look_does_not_read_after_a_press_is_not_pressed_again(
    ctx, monkeypatch, tmp_path, capsys
):
    """The button found after the press, but no look read the knob's
    height: it is not judged, so it is neither pressed again nor gripped."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (BUTTON, None), (BUTTON, None)])
    assert code == 1 and rec.events[-3:] == ["aim:reach-after", "aim:reach-after", "home"]
    assert rec.events.count("depth:press") == 1 and ctx.client.gripper_sent == []
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert (knob["knob_up_mm"], knob["call"]) == (None, "unread")
    assert "STOP: the wrist read no height for the knob after press 1 — it is not pressed again" in (
        capsys.readouterr().out
    )


# ---- the look from over the lid (HOVER_CHECK) --------------------------------------------------------------

HOVER_UP = ["depth:rise", "hover:up"]  # the rise up the stroke and on up over the lid: one execution
# the grip from there: hover:up flown back down to the stroke's start, then the grip's stroke; flown as two
# (GRIP_TOUCH), as the grip from the look pose
HOVER_GRIP = ["grip:open", "hover:down", "grip:approach", "grip:down"]
HOVER_GRIP_RUNS = [HOVER_GRIP[:-1], HOVER_GRIP[-1:]]
HOVER_BACK = ["hover:down", "depth:turn-back", "reach:slide-out"]  # from over the lid back to the look pose: one


def test_a_knob_read_up_from_over_the_lid_is_gripped_from_there_with_no_way_back_and_no_look(
    ctx, monkeypatch, tmp_path, capsys
):
    """Owner 2026-11-30, of 17:55's run (its hold felt no button, so no grip straight from the press): "after the
    lid was pressed and opened, the arm moved back to check, but it doesn't need to do that, it can just check by
    hovering over the opened lid". The rise goes on up over the lid as ONE execution, the wrist aims there
    ('reach-hover') and reads the knob up, the button and its lid where they were: the grip comes down from there —
    hover:up flown back to the stroke's start, then the grip's stroke — and the lid comes off as from the look pose.
    No way back to the look pose (17:55: 7.1 s), no look there, no way in again from it (5.6 s)."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], hover=True)
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *HOVER_UP,
        "aim:reach-hover",
        *HOVER_GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    runs = [names for names, _g in _executions(rec)]
    assert runs == [["reach:look"], WAY_IN, HOVER_UP, *HOVER_GRIP_RUNS, CLOSE + CARRY, RELEASED, HOMED]
    up, down = rec.legs["hover:up"], rec.legs["hover:down"]
    assert [list(p.positions) for p in down.traj.points] == [list(p.positions) for p in up.traj.points][::-1]
    (hover,) = (r for r in rows if r["leg"] == "hover")
    assert (hover["press"], hover["planned"], hover["flown"], hover["found"], hover["grip"]) == (
        1,
        True,
        True,
        True,
        True,
    )
    assert (hover["call"], hover["knob_up_mm"], hover["shift_mm"], hover["back_mm"]) == ("open", 9.0, 0.0, 0)
    assert hover["lid_dz_mm"] == pytest.approx(0.4) and hover["why"] is None
    assert not [r for r in rows if r["leg"] in ("reach_knob", "reach-after")]  # no look from the look pose
    (grip,) = (r for r in rows if r["leg"] == "reach_grip")
    assert grip["from_hover"] is True and grip["attempt"] == 1
    assert grip["lid_z"] == pytest.approx(BUTTON[2] - 0.006 + rlo.GRIP_LID_ABOVE_HELD_M)  # where the hold held the pads
    # nothing planned while the hover flew; the carry and home after the set-down while the grip's way in did
    planned = {name: at for name, at in rec.plans}
    assert planned["lid:carry"] == planned["home"] == rec.events.index("grip:down")
    assert [at for name, at in rec.plans if name == "home"] == [rec.events.index("grip:down")]
    out = capsys.readouterr().out
    assert "ONE MOTION from the button up over the lid: depth:rise, hover:up — the wrist lens" in out
    assert "HOVER AFTER PRESS 1: knob UP 9.0 mm — the box is open, seen from over the lid" in out
    assert "ONE MOTION from over the lid to the knob: hover:down, grip:approach, then grip:down" in out
    assert "back to the look pose" not in out and "LID GRIPPED" in out


def test_a_knob_read_flush_from_over_the_lid_is_judged_at_the_look_pose_and_pressed_again_as_ever(
    ctx, monkeypatch, tmp_path, capsys
):
    """The hover reads the knob 2.0 mm over its lid: not up, so not gripped from there. The hand goes on from the
    hover to the look pose (hover:up flown back, then the way down backwards: ONE execution), the look there
    reads it flush twice and the press goes once more, as it always has; after that press the hover reads it up,
    and the lid comes off from there."""
    aims = [(BUTTON, 0.4), (BUTTON, 2.0), (BUTTON, 2.0), (BUTTON, 1.5), (UP, 8.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, hover=True)
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *HOVER_UP,
        "aim:reach-hover",
        *HOVER_BACK,
        "aim:reach-after",
        "aim:reach-after",
        *WAY_IN,
        "hold",
        *HOVER_UP,
        "aim:reach-hover",
        *HOVER_GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    runs = [names for names, _g in _executions(rec)]
    assert runs[2:4] == [HOVER_UP, HOVER_BACK]
    hovers = [(r["press"], r["call"], r["grip"]) for r in rows if r["leg"] == "hover"]
    assert hovers == [(1, "shut", False), (2, "open", True)]
    knobs = [(r["press"], r["popped"], r["call"]) for r in rows if r["leg"] == "reach_knob"]
    assert knobs == [(1, False, "shut")]
    out = capsys.readouterr().out
    assert (
        "HOVER AFTER PRESS 1: the knob 2.0 mm above the lid, not up — back to the look pose to look at the knob" in out
    )
    assert "ONE MOTION from over the lid back to the look pose: hover:down, depth:turn-back, reach:slide-out" in out
    assert "pressing once more — the same press, from the look pose" in out
    assert "HOVER AFTER PRESS 2: knob UP 8.0 mm" in out


def test_a_hover_that_finds_no_button_goes_on_to_the_look_pose_and_the_look_there_decides(
    ctx, monkeypatch, tmp_path, capsys
):
    """No button from over the lid: on to the look pose, home planned from there while the hand flies to it, and
    the look there reads the knob up: the grip from the look pose, as before the hover was written."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), None, (UP, 9.0)], hover=True)
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *HOVER_UP,
        "aim:reach-hover",
        *HOVER_BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    (hover,) = (r for r in rows if r["leg"] == "hover")
    assert (hover["found"], hover["grip"], hover["call"]) == (False, False, "unread")
    assert hover["why"] == "the wrist does not find the button from over the lid (no circle)"
    # home planned from the look pose while the hand flew there from over the lid, for a stop there
    assert [at for name, at in rec.plans if name == "home"][0] == rec.events.index("aim:reach-after")
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert knob["popped"] is True
    (grip,) = (r for r in rows if r["leg"] == "reach_grip")
    assert "from_hover" not in grip
    out = capsys.readouterr().out
    assert "HOVER AFTER PRESS 1: the wrist does not find the button from over the lid (no circle) — back to" in out


@pytest.mark.parametrize(
    "case, off, dz, code, knob_stop",
    [
        ("lid lower", (0.0, 0.0), -0.009, 1, "the press moved the box: its lid -9 mm"),
        ("lid far higher", (0.0, 0.0), 0.040, 1, "the press moved the box: its lid +40 mm"),
        ("lid rose", (0.0, 0.0), 0.0096, 0, None),
        ("button off", (0.025, 0.0), 0.0, 0, None),
        ("box moved past following", (0.050, 0.0), 0.0, 1, "the press MOVED the box 50.0 mm, farther than the 40"),
    ],
)
def test_a_knob_up_over_a_lid_or_button_off_is_the_look_poses_to_judge_and_every_stop_of_it_still_fires(
    ctx, monkeypatch, tmp_path, capsys, case, off, dz, code, knob_stop
):
    """The hover reads the knob up, but the lid HOVER_LID_SAME_M or more from where the look before the press read
    it, or the button more than SLIDE_OK_M from where the box was last seen: not gripped from there — two views
    are two footings, and those are the look's verdicts. On to the look pose, which reads it as before: the box
    moved, STOP, home, nothing gripped; the lid risen with its knob up, gripped with the rise added; a slide
    confirmed by a second reading, followed and gripped there; one past REGRIP_MAX_M, STOP."""
    after = (BUTTON[0] + off[0], BUTTON[1] + off[1], BUTTON[2] - 0.0004 + dz + 0.009)  # the knob 9 mm up
    aims = [(BUTTON, 0.4), (after, 9.0), (after, 9.0), (after, 9.0)]  # the look's, the hover's, the look's twice
    got, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, hover=True)
    assert got == code
    (hover,) = (r for r in rows if r["leg"] == "hover")
    assert (hover["found"], hover["call"], hover["grip"]) == (True, "open", False)
    if off != (0.0, 0.0):
        assert hover["why"].startswith("the button %.0f mm from where the box was last seen" % (1000 * off[0]))
    else:
        assert hover["why"].startswith("its lid %+.0f mm from where the look before the press read it" % (1000 * dz))
    i = rec.events.index("aim:reach-hover")
    assert rec.events[i + 1 : i + 4] == HOVER_BACK and rec.events[i + 4] == "aim:reach-after"
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    if knob_stop is None:
        assert knob["stop"] is None
    else:
        assert knob["stop"].startswith(knob_stop), knob["stop"]
    gripped = [r for r in rows if r["leg"] == "reach_grip"]
    assert bool(gripped) == (code == 0) and not any(g.get("from_hover") for g in gripped)
    if case == "lid rose":
        assert knob["lid_rose"] is True and gripped[0]["lid_z"] == pytest.approx(
            BUTTON[2] - 0.006 + rlo.GRIP_LID_ABOVE_HELD_M + dz
        )
    if case == "button off":
        assert knob["followed"] is True and knob["confirmed"] is True
    if code == 1:
        assert rec.events[-1] == "home" and ctx.client.gripper_sent == []
    assert "back to the look pose to look at the knob" in capsys.readouterr().out


def test_where_no_hover_is_planned_the_way_back_and_the_look_are_todays_said_in_one_line(
    ctx, monkeypatch, tmp_path, capsys
):
    """The hover asks the wrist's newest frame (its picture's size, the lens's mount): with none, no hover is
    planned, and the way back to the look pose and the look there are today's, the run saying why in one line."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], hover=None)
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    (hover,) = (r for r in rows if r["leg"] == "hover")
    assert (hover["planned"], hover["why"]) == (False, "no wrist frame yet")
    out = capsys.readouterr().out
    assert "HOVER: not planned (no wrist frame yet) — back to the look pose to look at the knob" in out
    assert "ONE MOTION from the button back to the look pose: depth:rise, depth:turn-back, reach:slide-out" in out


@pytest.mark.parametrize("end", ["stopped", "rejected"])
def test_a_way_up_over_the_lid_that_stops_holds_and_one_that_never_started_goes_back_as_ever(
    ctx, monkeypatch, tmp_path, capsys, end
):
    """The hover's way up (the third goal, after the look and the way in) stopped part-way: STOP, the springs let
    go, the arm holds where it stands, nothing gripped. Refused before it moved: the pads still on the button,
    the way back to the look pose from there as ever, and the look decides."""
    ends = {3: trp.STOPPED if end == "stopped" else trp.REJECTED}
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], hover=True, ends=ends)
    (hover,) = (r for r in rows if r["leg"] == "hover")
    assert (hover["planned"], hover["flown"]) == (True, False)
    out = capsys.readouterr().out
    if end == "stopped":
        assert code == 1 and ctx.client.lets_go and "aim:reach-hover" not in rec.events
        assert "STOP: the way up over the lid stopped during" in out and "the arm holds" in out
        assert not any(n.startswith("grip:") for n in rec.events)
    else:
        assert code == 0
        i = rec.events.index("hover:up")
        assert rec.events[i + 1 : i + 5] == [*BACK, "aim:reach-after"] and "aim:reach-hover" not in rec.events
        assert "HOVER: its way up did not start (goal rejected by the driver) — back to the look pose" in out


BACK_OUT = ["grip:up", "depth:turn-back", "reach:slide-out"]  # the grip's way down backwards, to the look pose


def test_fingers_that_close_on_air_back_out_shut_the_way_they_came(ctx, monkeypatch, tmp_path, capsys):
    """The close reads air (outside the grip band, at its target: nothing
    between the pads): nothing is lifted. The fingers stay shut (no 0.7 s
    open first), the hand backs out the grip's way down to the look pose,
    the wrist aims at the knob again there (_regrip) — here it finds none,
    so the second grip comes down where the first went, GRIP_RETRY_LOWER_M
    lower; on air again, it backs out once more and goes home: exit 1."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], knuckle=AIR)
    assert code == 1
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *BACK_OUT,
        "aim:reach-regrip",
        *GRIP,
        *CLOSE,
        *CARRY,
        *BACK_OUT,
        "home",
    ]
    assert (CLOSE + CARRY, []) in _executions(rec)  # the close's run returned at the close: handed, nothing sent
    assert [r["leg"] for r in rows if r["leg"].startswith(("lid:", "place:"))] == []
    results = [r for r in rows if r["leg"] == "reach_grip_result"]
    assert [(r["ok"], r["retry"]) for r in results] == [(False, True), (False, False)] and "0.790" in results[0][
        "detail"
    ]
    out = capsys.readouterr().out
    assert "GRIP MISSED" in out and "coming down 10 mm lower" in out
    assert (
        "the wrist does not find the button again from the look pose (no circle): gripping once more where the "
        "first grip went" in out
    )


# ---- a grip on air, tried once more at the knob aimed at again -----------------

# 12:03:52 2026-10-29: the grip came down where the press was aimed, 11 mm
# short of the knob; from the look pose the wrist sees it there
REGRIP = (BUTTON[0] + 0.011, BUTTON[1], BUTTON[2] + 0.009)


def _grip_ways(monkeypatch, refuse=()):
    """solve_grip_way with the button each call went by kept, the calls
    numbered in `refuse` (the first is 1) unsolved."""
    real, asked = rlo.solve_grip_way, []

    def solve(ctx_, cfg_, button, tilt, q_from, lid_z):
        asked.append((tuple(float(v) for v in button), float(lid_z), tilt))
        if len(asked) in refuse:
            return None, "no straight-down hand reaches the knob"
        return real(ctx_, cfg_, button, tilt, q_from, lid_z)

    monkeypatch.setattr(rlo, "solve_grip_way", solve)
    return asked


def test_a_grip_on_air_is_aimed_again_from_the_look_pose_and_gripped_once_more_where_the_knob_is(
    ctx, monkeypatch, tmp_path, capsys
):
    """12:03:52 2026-10-29: the fingers closed on air (0.789 against the
    band [0.30, 0.55]) 11 mm short of the knob, and the run went home, exit
    1. Now the hand backs out to the look pose (the fingers, shut on nothing, stay shut), the wrist
    aims at the knob again from there — once — and the hand comes down to
    the knob it sees, the first grip's tilt kept, GRIP_RETRY_LOWER_M (1 cm)
    lower (owner 2026-10-30): the second close holds it, and the lid comes
    off as ever, exit 0. The record says each step."""
    asked = _grip_ways(monkeypatch)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)], knuckle=[AIR, KNOB_ON]
    )
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *BACK_OUT,
        "aim:reach-regrip",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    assert rec.events.count("aim:reach-regrip") == 1 and rec.events.count("grip:close") == 2
    # the re-aim at the popped knob asks for REGRIP_AIM_HITS agreeing hits; every other aim the reach-out's own
    assert [h for tag, h in rec.aim_hits if tag == "reach-regrip"] == [rlo.REGRIP_AIM_HITS] == [3]
    assert all(h is None for tag, h in rec.aim_hits if tag != "reach-regrip")
    # the second way down solved for the re-aimed button, at the first's height, lid and tilt
    (first, lid1, tilt1), (second, lid2, tilt2) = asked
    assert first == pytest.approx(BUTTON) and second == pytest.approx((REGRIP[0], REGRIP[1], BUTTON[2]))
    assert tilt2 == tilt1 and lid2 == pytest.approx(lid1 - rlo.GRIP_RETRY_LOWER_M) and rlo.GRIP_RETRY_LOWER_M == 0.010
    grips = [r for r in rows if r["leg"] == "reach_grip"]
    assert grips[1]["lid_z"] == pytest.approx(grips[0]["lid_z"] - 0.010, abs=1e-4)
    assert grips[1]["pads_z"] == pytest.approx(grips[0]["pads_z"] - 0.010, abs=1e-4)
    grips = [r for r in rows if r["leg"] == "reach_grip"]
    assert [(g["attempt"], g["button"][:2]) for g in grips] == [
        (1, pytest.approx(list(BUTTON[:2]))),
        (2, pytest.approx(list(REGRIP[:2]))),
    ]
    (regrip,) = (r for r in rows if r["leg"] == "reach_regrip")
    assert (regrip["found"], regrip["outcome"], regrip["knob_up_mm"]) == (True, "grip again", 9.0)
    assert regrip["shift_mm"] == pytest.approx(11.0) and regrip["xyz"] == pytest.approx(list(REGRIP))
    results = [
        (r["attempt"], r["ok"], r.get("on_air"), r.get("retry")) for r in rows if r["leg"] == "reach_grip_result"
    ]
    assert results == [(1, False, True, True), (2, True, None, None)]
    out = capsys.readouterr().out
    assert "GRIP MISSED" in out and "RE-AIMED from the look pose" in out and "GRIP ONCE MORE" in out
    assert "LID GRIPPED" in out and out.rstrip().endswith("arm home")
    assert ctx.client.lets_go == []  # nothing stopped part-way: nothing let go


def test_a_grip_from_over_the_lid_on_air_backs_out_up_over_the_lid_and_is_aimed_again_from_there(
    ctx, monkeypatch, tmp_path, capsys
):
    """The knob read up from over the lid, the grip from there closes on air: the hand backs out the way it came
    down — the grip's stroke, then hover:down flown back — to the hover, the wrist aims at the knob again from there
    (judged against the hover's own reading of it, one pose by one method), and the second grip goes as a second
    grip always has, 1 cm lower, its way solved from where the hand stands; the run says from where."""
    asked = _grip_ways(monkeypatch)
    aims = [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, knuckle=[AIR, KNOB_ON], hover=True)
    assert code == 0
    i = rec.events.index("aim:reach-regrip")
    assert rec.events[: i + 1] == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *HOVER_UP,
        "aim:reach-hover",
        *HOVER_GRIP,
        *CLOSE,
        *CARRY,
        "grip:up",
        "reach:slide-out",
        "aim:reach-regrip",
    ]
    assert rec.events[i + 1 :] == [*GRIP, *CLOSE, *CARRY, *HOME]
    # back up the grip's stroke and the hover's line: the hand at the hover again, where the knob was read
    up, back = rec.legs["hover:up"], rec.legs["reach:slide-out"]
    assert [list(p.positions) for p in back.traj.points] == [list(p.positions) for p in up.traj.points]
    # the first grip was the hover's own way down; only the second is solved, 1 cm lower, at the re-aimed knob
    ((second, lid2, _tilt),) = asked
    assert second == pytest.approx((REGRIP[0], REGRIP[1], BUTTON[2]))
    grips = [(r["attempt"], r.get("from_hover", False)) for r in rows if r["leg"] == "reach_grip"]
    assert grips == [(1, True), (2, False)]
    (regrip,) = (r for r in rows if r["leg"] == "reach_regrip")
    assert (regrip["found"], regrip["outcome"]) == (True, "grip again")
    assert regrip["move_mm"] == pytest.approx([11.0, 0.0])  # from the hover's own reading
    out = capsys.readouterr().out
    assert "backing out up over the lid, aiming at the knob once more" in out
    assert "RE-AIMED from over the lid" in out and "LID GRIPPED" in out


def test_a_grip_from_over_the_lid_that_fails_backs_out_to_the_hover_and_goes_home_through_the_clear(
    ctx, monkeypatch, tmp_path, capsys
):
    """Review of 2026-12-01 (M1): a grip from the hover that fails — the fingers stopped wide, on something larger
    than the knob: not a miss a re-aim mends — backs out the way it came down, and that way ends at the hover, over
    the box. Home from there goes as every stop over the box does (reach_press._home_from_over_box: up and back
    clear of the box's padded volume first, then home planned there), never by a home planned at the hover: none is
    planned while the back-out flies, and none is kept for the stop."""
    real_over, real_back, real_legs = rp._home_from_over_box, rlo._back_to_look, rp._home_legs
    order, over = [], []

    def from_over_box(ctx_, cfg_, runner_, result):
        over.append(([float(v) for v in ctx_.client.joints()], result.why, ctx_.home_ahead))
        return real_over(ctx_, cfg_, runner_, result)

    def back_to_look(*a, **k):
        got = real_back(*a, **k)
        order.append(("back", a[7] if len(a) > 7 else k.get("at_hover", False)))
        return got

    def home_legs(ctx_, cfg_, start=None):
        order.append(("home planned", "ahead" if start is not None else "where the arm stands"))
        return real_legs(ctx_, cfg_, start=start)

    monkeypatch.setattr(rp, "_home_from_over_box", from_over_box)
    monkeypatch.setattr(rlo, "_back_to_look", back_to_look)
    monkeypatch.setattr(rp, "_home_legs", home_legs)
    aims = [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, knuckle=0.2, hover=True)
    assert code == 1
    i = rec.events.index("grip:up")
    assert rec.events[: i + 2] == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *HOVER_UP,
        "aim:reach-hover",
        *HOVER_GRIP,
        *CLOSE,
        *CARRY,
        "grip:open",
        "grip:up",
        "reach:slide-out",
    ]
    assert rec.events[i + 2 :] in (["home"], ["depth:clear", "home"])  # the clear, where the hand is not high already
    assert "aim:reach-regrip" not in rec.events
    # the back-out ended at the hover, and home went from there through the clear, with no home in hand
    hover_end = [float(v) for v in rec.legs["hover:up"].traj.points[-1].positions]
    ((q, why, ahead),) = over
    assert q == pytest.approx(hover_end) and ahead is None and why.startswith("the grip failed (")
    back = order.index(("back", True))
    assert ("home planned", "ahead") not in order[back:]  # nothing planned at the hover while the back-out flew
    assert ("home planned", "where the arm stands") in order[back:]
    out = capsys.readouterr().out
    assert "GRIP FAILED" in out and "STOP: the grip failed (" in out and "— returning home" in out


class _HighChain(_Chain):
    """_Chain with the hand 30 mm higher wherever it stands: the stroke's start as 17:55's sight stood it (80 mm over
    the top), high enough for the grip's way down onto a lid met 49 mm over the cameras' top (the fake's own hand
    stands too low for more than 40)."""

    def fk(self, q):
        R, t = super().fk(q)
        return R, np.asarray(t, float) + np.array([0.0, 0.0, 0.03])


@pytest.mark.parametrize("hover", [True, None], ids=["from over the lid", "no hover planned"])
def test_1755s_press_that_let_go_is_read_from_over_the_lid_and_gripped_down_to_where_its_pads_met_the_button(
    ctx, monkeypatch, tmp_path, capsys, hover
):
    """Review of 2026-12-01 (S4), the merged code's default for 17:55's case: the cameras' top at 0.2476, the press's
    watch met the button with the pads at 0.297 (+49.4 mm), the push then slid and let go — nothing held (here a
    hold that felt nothing), so no grip straight from the press (GRIP_FROM_PRESS on, as on the robot). Up over
    the lid (HOVER_CHECK), the knob read up there, and the grip comes down from there to where the pads met the
    button (grip_lid_z's met top: met_top_z, 0.277 that day; here the same 49.4 mm over the fake's top), not to
    the cameras' top. With no hover planned, the look pose's grip goes to the same lid."""

    def let_go(*_a):
        return dp.DepthPress(free=True, contact=True, felt=False, judged=False, press_n=2.0)

    met = BUTTON[2] + (0.297 - 0.2476)
    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0)],
        before_hold=let_go,
        met=met,
        hover=hover,
        from_press=True,
        chain=_HighChain(),
    )
    assert code == 0
    lid = rlo.met_top_z(met, trp.DOWN_QUAT)
    assert lid == pytest.approx(met - FINGERS_PAST_MODEL_M) and lid > BUTTON[2] + 0.025
    (grip,) = (r for r in rows if r["leg"] == "reach_grip")
    assert grip["lid_z"] == pytest.approx(lid) and grip["pads_z"] == pytest.approx(lid - rlo.GRIP_BELOW_LID_M)
    i = rec.events.index("hold")
    if hover:
        assert rec.events[i + 1 : i + 8] == [*HOVER_UP, "aim:reach-hover", *HOVER_GRIP]
        assert "reach:slide-out" not in rec.events and "aim:reach-after" not in rec.events
        (h,) = (r for r in rows if r["leg"] == "hover")
        assert (h["planned"], h["grip"], grip["from_hover"]) == (True, True, True)
        assert "the pads met it at %.3f" % lid in grip["how"]
    else:
        assert rec.events[i + 1 : i + 5] == [*BACK, "aim:reach-after"]
        (h,) = (r for r in rows if r["leg"] == "hover")
        assert h["planned"] is False and "from_hover" not in grip
    assert not [r for r in rows if r["leg"] == "grip_open"]  # no grip straight from the press: nothing held
    out = capsys.readouterr().out
    assert "LID GRIPPED" in out and out.rstrip().endswith("arm home")


def test_a_grip_on_air_twice_backs_out_and_goes_home_after_one_retry_only(ctx, monkeypatch, tmp_path, capsys):
    """The second close reads air as well: the hand backs out to the look
    pose once more, the fingers shut, and goes home from there, exit 1 —
    never a third grip, nor a second re-aim, whatever the wrist would see."""
    plans = _home_plans(monkeypatch)
    aims = [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0), (REGRIP, 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, knuckle=AIR)
    assert code == 1
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *BACK_OUT,
        "aim:reach-regrip",
        *GRIP,
        *CLOSE,
        *CARRY,
        *BACK_OUT,
        "home",
    ]
    results = [(r["attempt"], r["ok"], r["on_air"], r["retry"]) for r in rows if r["leg"] == "reach_grip_result"]
    assert results == [(1, False, True, True), (2, False, True, False)]
    assert len([r for r in rows if r["leg"] == "reach_regrip"]) == 1
    # home flown is the one planned while the second back-out flew, from where it ends
    assert rec.legs["home"] is plans[-1][1][-1] and plans[-1][0] == pytest.approx(
        rec.legs["reach:slide-out"].goal_joints
    )
    out = capsys.readouterr().out
    assert "GRIP FAILED AGAIN, 10 mm lower" in out
    assert "STOP: the grip failed twice, the second time 10 mm lower (grip 0.790" in out


def test_a_re_aim_that_finds_no_knob_grips_once_more_where_the_first_went(ctx, monkeypatch, tmp_path, capsys):
    """A re-aim that finds no button sends the second grip where the first
    went — the press's and the look's aim — GRIP_RETRY_LOWER_M lower: it
    holds the knob, and the lid comes off."""
    asked = _grip_ways(monkeypatch)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0), None], knuckle=[AIR, KNOB_ON]
    )
    assert code == 0 and rec.events.count("grip:close") == 2
    (first, lid1, _t1), (second, lid2, _t2) = asked
    assert second == pytest.approx(first) and lid2 == pytest.approx(lid1 - rlo.GRIP_RETRY_LOWER_M)
    (note,) = (r for r in rows if r["leg"] == "reach_regrip")
    assert (note["found"], note["outcome"]) == (False, "grip again where the first went")
    assert (
        "the wrist does not find the button again from the look pose (no circle): gripping once more where the "
        "first grip went" in capsys.readouterr().out
    )


@pytest.mark.parametrize("shift, regrips", [(0.0193, True), (0.045, False)], ids=["19 mm: 10:58", "45 mm"])
def test_a_knob_the_re_aim_finds_nudged_is_gripped_where_it_is_and_one_far_off_is_the_box_moved(
    ctx, monkeypatch, tmp_path, capsys, shift, regrips
):
    """2026-10-30 10:58: the fingers closed over the knob, and the re-aim —
    once it no longer took the lid's 60 mm ring for the knob — saw it 19 mm
    from where the first grip went: the lid nudged. Within REGRIP_MAX_M the
    second grip goes where the knob is now, GRIP_RETRY_LOWER_M lower;
    farther, the box moved, and the arm goes home from the look pose."""
    asked = _grip_ways(monkeypatch)
    nudged = (BUTTON[0] + shift, BUTTON[1], BUTTON[2] + 0.009)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0), (nudged, 7.7)], knuckle=[AIR, KNOB_ON]
    )
    (note,) = (r for r in rows if r["leg"] == "reach_regrip")
    if regrips:
        assert code == 0 and rec.events.count("grip:close") == 2 and note["outcome"] == "grip again"
        (_first, lid1, _t1), (second, lid2, _t2) = asked
        assert second[:2] == pytest.approx(nudged[:2]) and lid2 == pytest.approx(lid1 - rlo.GRIP_RETRY_LOWER_M)
        assert "RE-AIMED from the look pose" in capsys.readouterr().out
    else:
        assert code == 1 and rec.events[-1] == "home" and note["outcome"] == "home" and len(asked) == 1
        assert "mm from where the box was last seen from the look pose — the box moved" in capsys.readouterr().out


def test_a_re_aim_with_no_way_down_to_the_knob_sends_the_arm_home_from_the_look_pose(
    ctx, monkeypatch, tmp_path, capsys
):
    """After a close on air the re-aim finds the knob, but no way down to it
    solves: home from the look pose, flying the home planned while the
    back-out flew (no planner call at rest), exit 1 — nothing gripped again."""
    _grip_ways(monkeypatch, (2,))
    plans = _home_plans(monkeypatch)
    aims = [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, knuckle=[AIR, KNOB_ON])
    assert code == 1
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *BACK_OUT,
        "aim:reach-regrip",
        "home",
    ]
    (note,) = (r for r in rows if r["leg"] == "reach_regrip")
    assert (note["found"], note["outcome"]) == (True, "grip again")
    assert [r["attempt"] for r in rows if r["leg"] == "reach_grip_refused"] == [2]
    (ahead,) = (r for r in rows if r["leg"] == "home_ahead")
    assert ahead["flown"] is True and rec.legs["home"] is plans[-1][1][-1]
    assert (
        "STOP: the hand does not come down to the re-aimed knob (no straight-down hand reaches the knob) — the "
        "lid is not taken off" in capsys.readouterr().out
    )


def test_a_grip_that_fails_but_not_on_air_is_not_tried_again(ctx, monkeypatch, tmp_path, capsys):
    """Fingers stopped wide, below the grip band, closed on something larger
    than the knob: not a miss a re-aim mends. They open, the hand backs out
    and goes home, as before: no re-aim. Nor is a gripper that failed, or an
    open, ever a close on air (_on_air)."""
    from box_opening.runtime.runner import LegResult

    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)], knuckle=0.2
    )
    assert code == 1
    assert rec.events[-len(BACK_OUT) - 8 :] == [*CLOSE, *CARRY, "grip:open", *BACK_OUT, "home"]
    assert "aim:reach-regrip" not in rec.events and not [r for r in rows if r["leg"] == "reach_regrip"]
    (result,) = (r for r in rows if r["leg"] == "reach_grip_result")
    assert (result["on_air"], result["retry"]) == (False, False)
    assert "GRIP FAILED" in capsys.readouterr().out
    band = (0.30, 0.55)
    assert rlo._on_air(LegResult("grip:close", "arrived", False, "", gripper_pos=0.789), band)
    assert not rlo._on_air(LegResult("grip:close", "arrived", False, "", gripper_pos=0.2), band)
    assert not rlo._on_air(LegResult("grip:close", "failed", False, "", gripper_pos=0.789), band)
    assert not rlo._on_air(LegResult("grip:open", "arrived", False, "", gripper_pos=0.789), band)
    assert not rlo._on_air(LegResult("grip:close", "arrived", True, "band unchecked"), band)


class _ReachingChain(_Chain):
    """_Chain whose fk puts the hand where the straight line that ended at
    those joints went (its IK reaching the target), so a line from where the
    arm stands to somewhere else has a length; and whose turning walk flies
    (the way back to the look pose from a rise off the stroke)."""

    def __init__(self):
        super().__init__()
        self.at = {}

    def straight_line(self, q0, xyz, quat, max_step_rad=None):
        pts, why = super().straight_line(q0, xyz, quat, max_step_rad)
        if pts:
            self.at[tuple(round(float(v), 9) for v in pts[-1])] = list(xyz)
        return pts, why

    def walk(self, q0, xyz, quat, step_m=None, step_rad=None, max_step_rad=None):
        return self.straight_line(q0, xyz, quat)

    def fk(self, q):
        R, t = super().fk(q)
        return R, np.array(self.at.get(tuple(round(float(v), 9) for v in q), t), float)


FREE_AIR_RUNS = {
    "lid off": {},
    "grip on air": dict(knuckle=AIR),
    # no way back up the stroke: a straight line to its start, then the walk from there to the look pose
    "off the stroke": dict(rise=lambda chain_, stroke, q, join_above_m=None: None, chain=_ReachingChain()),
    # no home plans after the set-down, the carry's lookahead's nor again (plan_home_after): the retreat alone,
    # then home from up there
    "no home after the set-down": {},
    # the release's retreat and home turned down by the driver (the 7th goal: the lift to the set-down is the 6th,
    # after the grip's way in and its watched last stretch): the retreat alone, then home
    "the retreat and home refused": dict(ends={7: trp.REJECTED}, chain=_ReachingChain()),
}


@pytest.mark.parametrize("case", list(FREE_AIR_RUNS))
def test_the_full_runs_free_air_lines_fly_at_the_compliant_speed_and_only_under_the_wrists_ceiling(
    ctx, monkeypatch, tmp_path, case
):
    """Every plan-free line of the full run that moves in free air — the
    re-aim, the slide in and the turn of the way in and of the grip's, the
    rise, the turn back and the slide out (or, from a rise off the stroke,
    the walk back to the look pose), the grip's way back up after a close on
    air, the clear with the lid and the retreat from it (with home, or alone
    where home does not plan or fly) — flies at COMPLIANT_FREE_LINE_SPEED,
    and every execution carrying one is re-timed under the wrist's
    COMPLIANT_QD_CEILING and meets its legs at COMPLIANT_JUNCTION_SPEED
    (Runner.retime_params). The legs that meet the button, the knob or the
    table keep their own speeds, the planned ones TRANSIT_SPEED, home
    HOME_NO_BODY_SPEED (constants: with no body model every home flies
    slow, under MEDIUM). Outside
    the run, the client as press_demo built it, free_line_speed is a
    guarded run's FREE_LINE_SPEED."""
    from box_opening.constants import (
        COMPLIANT_FREE_LINE_SPEED,
        COMPLIANT_JUNCTION_SPEED,
        COMPLIANT_QD_CEILING,
        FREE_LINE_SPEED,
        HOME_NO_BODY_SPEED,
        TRANSIT_SPEED,
    )
    from box_opening.runtime import runner as runner_mod
    from box_opening.runtime.retime import RetimeParams
    from box_opening.runtime.runner import Runner

    flown, timed = [], []  # (name, speed) of every motion leg handed to the runner; (speeds, params) per re-timing
    real_run, real_group = Runner.run, runner_mod.retime_group

    def run(self, legs, execute, lookahead=None):
        flown.extend((lg.name, lg.speed) for lg in legs if lg.kind.value == "motion")
        return real_run(self, legs, execute, lookahead)

    def retime_group(trajs, speeds, vmax, params=RetimeParams(), folds=None, step_caps=None):  # noqa: B008 - frozen dataclass
        timed.append((list(speeds), params))
        return real_group(trajs, speeds, vmax, params, folds, step_caps)

    monkeypatch.setattr(Runner, "run", run)
    monkeypatch.setattr(runner_mod, "retime_group", retime_group)
    if case == "no home after the set-down":
        monkeypatch.setattr(
            rlo,
            "plan_home_after",
            lambda ctx_, cfg_, carry: (
                None,
                "home after the set-down "
                "(planning failed for home: MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION)",
            ),
        )
    assert rp.free_line_speed(ctx) == FREE_LINE_SPEED
    cfg = load_press_demo(PINK)
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], **FREE_AIR_RUNS[case])
    lid_off = case != "grip on air"
    assert code == (0 if lid_off else 1)
    want = {
        n: COMPLIANT_FREE_LINE_SPEED
        for n in (
            "reach:re-aim",
            "reach:slide-in",
            "depth:turn",
            "depth:rise",
            "depth:turn-back",
            "reach:slide-out",
            "grip:up",
            "lid:clear",
            "place:retreat",
            "place:down",
        )
    }  # the set-down's way down: free air
    # the stroke's own speed: here the faked way down's (test_reach_press._way_down), its press at TOUCH_SPEED
    want.update(
        {
            "depth:press": dp.TOUCH_SPEED,
            "grip:approach": cfg.grip_speed,
            "grip:down": dp.TOUCH_SPEED,
            "lid:lift": cfg.lift_speed,
            "place:touch": rlo.PLACE_TOUCH_SPEED,
            "reach:look": TRANSIT_SPEED,
            "lid:carry": TRANSIT_SPEED,
            "home": HOME_NO_BODY_SPEED,
        }
    )
    assert [(n, s) for n, s in flown if s != want[n]] == []
    names = {n for n, _s in flown}
    assert ("grip:up" in names) is not lid_off and ("place:retreat" in names) is lid_off
    runs = [legs for legs, _gains in rec.runs]
    if case == "off the stroke":
        # the walk from where the rise ends (here where the arm stands: the fake hand is at the stroke's start
        # already), not the way down backwards
        assert runs[2] == ["reach:slide-out"], runs
    elif case == "no home after the set-down":
        assert runs[-2:] == [["place:open", "place:retreat"], ["home"]], runs
    elif case == "the retreat and home refused":
        assert runs[-3:] == [RELEASED, ["place:retreat"], ["home"]], runs
    fast = [params for speeds, params in timed if COMPLIANT_FREE_LINE_SPEED in speeds]
    assert fast and all(
        p.qd_ceiling == COMPLIANT_QD_CEILING and p.junction_cruise == COMPLIANT_JUNCTION_SPEED for p in fast
    )
    assert not ctx.client.compliant and rp.free_line_speed(ctx) == FREE_LINE_SPEED  # put back once the run is over


def test_a_lid_that_slipped_on_the_way_is_released_the_arm_goes_home_and_the_run_says_so(
    ctx, monkeypatch, tmp_path, capsys
):
    """The knuckle reads in the grip band at the lift's top and shut past the knob at the table: the lid
    left the fingers on the way, after the lift's top (on the clear or the carry). They open,
    the arm goes home, and the run ends STOP, the lid slipped out. Whatever the set-down's watch felt
    there was not the lid in the fingers meeting the table: the run does not say "SET-DOWN CONTACT: the
    lid met the table" of it (the flight view and the node read that line as the lid on the table; review
    2026-11-17), it says what was felt beside the slip."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], slipped=True)
    assert code == 1 and rec.events[-3:] == HOME
    (setdown,) = (r for r in rows if r["leg"] == "reach_setdown")
    assert setdown["kept"] is False and setdown["credible"] is True  # the watch felt something; the lid was gone
    out = capsys.readouterr().out
    assert "SET-DOWN CONTACT" not in out and "DONE" not in out
    assert (
        "the lid slipped on the way (the set-down felt a contact +12 mm from where the plan put the table: not the "
        "lid's, which had left the fingers)"
    ) in out
    assert out.rstrip().endswith(
        "STOP: the arm is home, but the lid slipped out of the fingers on the way to [%.2f, %.2f]"
        % tuple(ctx.lid_drop.xyz[:2])
    )


# ---- the fingers read at the lift's top (SLIP_CHECK) ------------------------------------------------------


def _fresh_ctx():
    """The `ctx` fixture's, afresh: for a second run in one test."""
    from conftest import CFG, LID_SPOT, FakeClient, FakeStore

    from box_opening.primitives.core import Ctx

    return Ctx(
        model=ContainerModel.load(CFG),
        cpose=ContainerPose(xyz=(0.45, 0.0, -0.07), yaw=0.0),
        client=FakeClient(),
        worlds=FakeStore(),
        config_path=CFG,
        lid_drop=LID_SPOT,
    )


def _backed_out_from(monkeypatch):
    """_grip_backwards with what each back-out was solved from kept: (the joints it starts at, None: the way
    down's planned end; the joints the last lift was planned to end at; ctx.lid_lifted then)."""
    real, kept = rlo._grip_backwards, []

    def spy(ctx_, way, world, q=None):
        lift = getattr(ctx_, "_last_lift", None)
        kept.append((None if q is None else [float(v) for v in q], lift, ctx_.lid_lifted))
        return real(ctx_, way, world, q)

    monkeypatch.setattr(rlo, "_grip_backwards", spy)
    real_run = rlo.plan_lift

    def plan(ctx_, cfg_, q_grip, quat):
        lift, why = real_run(ctx_, cfg_, q_grip, quat)
        ctx_._last_lift = None if lift is None else [float(v) for v in lift.q_top]
        return lift, why

    monkeypatch.setattr(rlo, "plan_lift", plan)
    return kept


def test_a_lid_that_slips_out_on_the_lift_is_a_grip_that_held_nothing_and_the_hand_grips_again(
    ctx, monkeypatch, tmp_path, capsys
):
    """Flatbot 2026-10-30 13:28:45: "the knob slipped as the lift began", and nothing read the fingers until
    the table — an empty hand carried, lowered and opened, STOP. Now the fingers are read on the way up (at
    the lift's top until 2026-12-04), the lid still over the box: as the lift begins the knuckle reads 0.79,
    shut on nothing, and that is a grip that held nothing, the flight stopped there. No clear, no carry and no
    set-down fly; the lid is not taken to be lifted (ctx.lid_lifted); the fingers, shut, stay shut; the hand
    backs out to the look pose from where it stands;
    the wrist aims again and the second grip takes the lid off, exit 0. The record never says the first grip
    held."""
    kept = _backed_out_from(monkeypatch)
    aims = [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, top=[AIR, None])
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *BACK_OUT,  # shut on nothing: no grip:open first
        "aim:reach-regrip",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    # the first one motion stopped as it began (nothing of it flown), the second flown to the table
    assert [r["outcome"] for r in rows if r["leg"] == "place:touch"] == ["stopped", "arrived"]
    # backed out from where the arm stood, the lid not taken to be lifted
    (q, _lift_top, lifted), *_more = kept
    assert q is not None and lifted is None and _more == []
    tops = [(r["attempt"], r["knuckle"], r["held"]) for r in rows if r["leg"] == "lift_top"]
    assert tops == [(1, AIR, False), (2, KNOB_ON, True)]
    results = [
        (r["attempt"], r["ok"], r.get("on_air"), r.get("retry")) for r in rows if r["leg"] == "reach_grip_result"
    ]
    assert results == [(1, False, True, True), (2, True, None, None)]
    (miss,) = (r for r in rows if r["leg"] == "reach_grip_result" and not r["ok"])
    assert miss["detail"].startswith("the lid slipped out of the fingers on the lift: grip 0.790 vs band [0.3, 0.55]")
    out = capsys.readouterr().out
    assert "LID SLIPPED on the way up" in out and "GRIP MISSED" in out and out.count("LID GRIPPED") == 1
    assert "closed on air" not in out  # the fingers held the knob; the lid came off it on the way up
    assert miss["slipped"] is True and "slipped" not in [r for r in rows if r["leg"] == "reach_grip_result"][1]
    assert out.rstrip().endswith("arm home") and ctx.client.lets_go == []


def test_fingers_that_stopped_short_of_shut_at_the_lift_s_top_open_before_the_hand_backs_out(
    ctx, monkeypatch, tmp_path
):
    """Out of the grip band at the lift's top but short of full shut (on the lid's lip, say): the fingers
    open first, or the hand would carry what they stopped on back up, as after a close that stalled on
    something."""
    aims = [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)]
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, aims, top=[0.70, None])
    assert code == 0
    first = rec.events.index("place:touch")  # the end of the one motion from the close, stopped as it began
    assert rec.events[first + 1 : first + 2 + len(BACK_OUT)] == ["grip:open", *BACK_OUT]


def test_a_lid_that_slips_out_on_the_lift_of_the_second_grip_backs_out_and_goes_home_saying_so(
    ctx, monkeypatch, tmp_path, capsys
):
    """No try left: the hand backs out from the lift's top and goes home, nothing carried, no set-down, and
    the run's last word says the lid slipped out of the fingers on the lift: the node's `lid_dropped`."""
    from box_opening import node

    aims = [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, top=AIR)
    assert code == 1
    assert rec.events[rec.events.index("aim:reach-regrip") :] == [
        "aim:reach-regrip",
        *GRIP,
        *CLOSE,
        *CARRY,
        *BACK_OUT,
        "home",
    ]
    # each one motion from the close stopped as it began: nothing of the clear or the set-down flown
    assert {r["outcome"] for r in rows if r["leg"] in ("lid:clear", "place:touch")} == {"stopped"}
    assert not [r for r in rows if r["leg"] in ("reach_setdown", "lid_put_back")]
    assert [r["ok"] for r in rows if r["leg"] == "reach_grip_result"] == [False, False]
    out = capsys.readouterr().out
    stop = "STOP: the grip failed twice, the second time 10 mm lower (the lid slipped out of the fingers on the lift"
    assert stop in out and "LID GRIPPED" not in out
    assert node.error_for("open_box", code, out.splitlines()).error_code == "lid_dropped"


def test_a_lid_that_slips_out_on_the_lift_straight_from_the_press_goes_back_to_the_look_pose_and_grips_from_there(
    ctx, monkeypatch, tmp_path, capsys
):
    """The grip straight from the press, the lid slipped out at the lift's top: back to the look pose the
    press's way back, from where the arm stands; the look decides (here the knob up), and the grip from the
    look pose takes the lid off, as after that grip's close on air."""
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], top=[AIR, None], from_press=True
    )
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *FROM_PRESS,
        "grip:down",
        *CLOSE,
        *CARRY,
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    results = [(r["attempt"], r["ok"]) for r in rows if r["leg"] == "reach_grip_result"]
    assert results == [(0, False), (1, True)]
    # the row tells the slip from a close on air here too, and only the miss carries it
    miss, held = (r for r in rows if r["leg"] == "reach_grip_result")
    assert miss["slipped"] is True and miss["from_press"] is True and "slipped" not in held
    assert (
        "the grip straight from the press: the lid slipped out of the fingers on the lift — back to the look pose"
        in (capsys.readouterr().out)
    )


def test_fingers_that_cannot_be_read_at_the_lift_s_top_are_taken_as_holding_the_lid_as_at_the_table(
    ctx, monkeypatch, tmp_path, capsys
):
    """No knuckle reading on the way up (at the lift's top until 2026-12-04): nothing says the lid left the
    fingers, and the run goes on, as the release at the table judges an unread knuckle."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], top=[[None]])
    assert code == 0 and rec.events.count("place:touch") == 1
    (top,) = (r for r in rows if r["leg"] == "lift_top")
    assert (top["knuckle"], top["held"]) == (None, True)
    assert "LIFT: no fresh knuckle reading came on the way up" in capsys.readouterr().out
    assert (top["reads"], top["settled"]) == (0, False)


@pytest.mark.parametrize("one_motion", [False], ids=["the spot chosen after the lift"])
def test_what_flies_from_the_lift_s_top_refused_before_it_starts_puts_the_lid_back_on_the_box(
    ctx, monkeypatch, tmp_path, capsys, one_motion
):
    """The lid held at the lift's top, 40 mm over the box, and what flies next (the clear, and the carry
    with it where the spot was chosen ahead) refused by the run's own checks before it started (here its
    start gate, once the lift, the 6th goal, has gone: the gate before the close passes): the lid goes back
    on the box the way it came off (put_lid_back) — never left in the air with nothing tried. (The spot chosen
    ahead, nothing flies from the lift's top since 2026-12-04: the lift flies on with the clear, the carry and
    the set-down, one goal from the close.)"""
    from box_opening.runtime.runner import Runner

    real = Runner._refusal

    def refusal(self, leg):
        if leg.name == "lid:clear" and len(ctx.client.executed) >= 6:
            return "the arm is 0.06 rad from the start"
        return real(self, leg)

    monkeypatch.setattr(Runner, "_refusal", refusal)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], one_motion=one_motion)
    assert code == 1 and "place:open" not in rec.events and "spot-stop" not in rec.events
    after = rec.events[rec.events.index("lid:clear") + (1 + len(CARRY) if one_motion else 1) :]
    assert after[:4] == ["lid:back-over", "lid:put-back", "lid:release", "lid:rise-off"] and after[-1] == "home"
    (back,) = (r for r in rows if r["leg"] == "lid_put_back")
    assert back["ok"] is True
    way = "lid's way to the table" if one_motion else "clear"
    out = capsys.readouterr().out
    assert "PUT BACK: the %s from the lift's top was refused before it started" % way in out
    assert ctx.client.lets_go == []


@pytest.mark.parametrize(
    "end",
    [("failed", {"message": "no result", "progress": 0.0}), trp.REJECTED],
    ids=["no result: it may have moved", "turned down by the driver"],
)
def test_what_flies_from_the_lift_s_top_that_failed_without_starting_holds_the_lid(
    ctx, monkeypatch, tmp_path, capsys, end
):
    """No progress from a goal the driver may have taken (no result): the arm may be moving, and no line is
    sent from joints read then. One the driver turned down moved nothing, but the way back is not sent
    unasked to that driver with the lid in the air (PR #87 review C5): either way the run stops, the arm
    holding the lid, as a carry that ended so does. The clear from the lift's top, the spot chosen after the
    lift (the spot chosen ahead, the lift flies on with the carry: the lift's own tests)."""
    from box_opening import node

    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], ends={7: end}, one_motion=False
    )
    assert code == 1 and rec.events[-1] == "lid:clear" and not [r for r in rows if r["leg"] == "lid_put_back"]
    assert len(ctx.client.executed) == 7 and ctx.client.lets_go == []  # nothing said it moved: no let-go
    out = capsys.readouterr().out
    assert "STOP: the clear from the lift's top did not start" in out and "PUT BACK" not in out
    assert node.error_for("open_box", code, out.splitlines()).error_code == "arm_holds"


def test_a_lift_that_may_have_moved_without_starting_holds_the_lid_and_never_opens_the_fingers(
    ctx, monkeypatch, tmp_path, capsys
):
    """The lift (the 6th goal, with the clear, the carry and the set-down since 2026-12-04) ends with no
    progress from a goal the driver may have taken (no result): the arm may be lifting the lid by its knob.
    The fingers are not opened on it and no way back is sent from joints read then: the run stops, the arm
    holding the lid, the record saying the lid is in the fingers (the knob was held at the close), the springs
    not let go where nothing said it moved — the node's arm_holds."""
    from box_opening import node

    ends = {6: ("failed", {"message": "no result", "progress": 0.0})}
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], ends=ends)
    assert code == 1 and len(ctx.client.executed) == 6 and ctx.client.lets_go == []
    after = rec.events[rec.events.index("place:touch") + 1 :]
    assert after == []  # no grip:open, no way back, no home
    assert [r["ok"] for r in rows if r["leg"] == "reach_grip_result"] == [True]
    out = capsys.readouterr().out
    assert "STOP: the lid's way from the box to the table did not start during " in out
    assert "the lid is let go where it lies" not in out
    assert node.error_for("open_box", code, out.splitlines()).error_code == "arm_holds"
    _the_lift_failed_in_the_flight_view(out, code)


def test_the_lid_s_way_off_the_box_that_may_have_moved_without_starting_holds_the_lid_with_the_slip_check_off(
    ctx, monkeypatch, tmp_path, capsys
):
    """Final gate F3 and R4, the slip check off (SLIP_CHECK): the close, the lift, the clear and the carry
    fly as one execution (the 6th goal), and it ends with no progress from a goal the driver may have taken
    (no result). The run stops as with the check on, in the one-motion shape's own words, the arm holding
    the lid, nothing let go; and the flight view, fed those words, shows the lift failed."""
    from box_opening import node

    monkeypatch.setattr(rlo, "SLIP_CHECK", False)
    ends = {6: ("failed", {"message": "no result", "progress": 0.0})}
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], ends=ends)
    assert code == 1 and len(ctx.client.executed) == 6 and ctx.client.lets_go == []
    assert rec.events[rec.events.index("lid:lift") + 1 :] == ["lid:clear", *CARRY]  # all sent, nothing after
    out = capsys.readouterr().out
    assert "STOP: the lid's way from the box to the table did not start during " in out
    assert "the lid is let go where it lies" not in out
    assert node.error_for("open_box", code, out.splitlines()).error_code == "arm_holds"
    _the_lift_failed_in_the_flight_view(out, code)


def _the_lift_failed_in_the_flight_view(out, code):
    """Final gate R4: the flight view, fed the run's console lines, shows the LIFT step failed, the arm
    holding where it stopped, and never says the lift ok."""
    view = _flight_view(out, code)
    assert any(" LIFT      FAIL " in line for line in view)
    assert not any(" LIFT      ok " in line or line.rstrip().endswith(" LIFT      ok") for line in view)
    assert view[-1].rstrip().endswith("arm: holding where it stopped")


@pytest.mark.parametrize("one_motion", [True, False], ids=["the spot chosen ahead", "the spot chosen after the lift"])
def test_a_lift_whose_first_execution_arrived_and_whose_last_the_driver_rejected_holds_the_lid(
    ctx, monkeypatch, tmp_path, capsys, one_motion
):
    """Final gate R1: the slip check off (SLIP_CHECK), the close, the lift and the clear fly together, and
    the clear here under springs of its own (gains), so the lift and the clear go out as two executions
    (legs.can_merge): the 6th goal, the lift, arrives — the lid is 40 mm over the box — and the 7th, the
    clear, is rejected by the driver. That rejection moved nothing, but the lift before it did: the fingers
    are never opened on the lid in the air and no back-out is sent. The run stops, the arm holding the
    lid, the springs let go where it stands (the lift said it moved) — the node's arm_holds; and the flight
    view shows the lift failed."""
    from box_opening import node

    monkeypatch.setattr(rlo, "SLIP_CHECK", False)
    real = rlo.plan_lift

    def own_springs(ctx_, cfg_, q, quat):
        lift, why = real(ctx_, cfg_, q, quat)
        if lift is not None:
            lift.legs[1].gains = 3  # a driver profile of its own: never merged with the lift
        return lift, why

    monkeypatch.setattr(rlo, "plan_lift", own_springs)
    ends = {7: trp.REJECTED}
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], ends=ends, one_motion=one_motion
    )
    assert code == 1 and len(ctx.client.executed) == 7
    lifted = [names for names, _gains in rec.runs if "lid:lift" in names]
    assert lifted and lifted[-1][-1] != "lid:lift"  # the clear (and the carry, ahead) in the same run
    after = rec.events[rec.events.index("lid:lift") + 1 :]
    assert "grip:open" not in after and not any(name in after for name in BACK_OUT) and "home" not in after
    assert ctx.client.lets_go == [7]
    assert [r["ok"] for r in rows if r["leg"] == "reach_grip_result"] == [True]
    out = capsys.readouterr().out
    # (the spot chosen ahead too: a lift that flies as two executions cannot carry the set-down's watch,
    # and the lift goes alone, the spot chosen after it — the one-motion shape's own words are the next
    # test's)
    assert "would not fly as one execution" in out or not one_motion
    assert "STOP: the lift stopped during lid:clear (goal rejected by the driver" in out
    assert "the lid is let go where it lies" not in out
    assert node.error_for("open_box", code, out.splitlines()).error_code == "arm_holds"
    _the_lift_failed_in_the_flight_view(out, code)


def test_a_lift_the_driver_rejected_lets_the_lid_go_on_the_box_and_backs_out(ctx, monkeypatch, tmp_path, capsys):
    """The lift (the 6th goal, with the clear, the carry and the set-down since 2026-12-04) rejected by the
    driver (client.NOT_TAKEN): nothing went to the arm, the knob is in the fingers and the lid on the box.
    The fingers open on it and the hand backs out, as before."""
    code, rec, _chain, _rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], ends={6: trp.REJECTED}
    )
    after = rec.events[rec.events.index("place:touch") + 1 :]
    assert after[: 1 + len(BACK_OUT)] == ["grip:open", *BACK_OUT]
    assert "the lift did not start (goal rejected by the driver" in capsys.readouterr().out


def test_a_ctrl_c_as_the_fingers_are_read_at_the_lift_s_top_flies_nothing_more(ctx, monkeypatch, tmp_path):
    """A cancel at the stop at the lift's top (the spot chosen after the lift; ahead, the fingers are read on
    the way up: the abort test after this), the lid in the fingers over the box: nothing flies after it, and
    the run's own handler lets the arm go, as at any other point with the lid held."""

    def ctrl_c(ctx_):
        raise KeyboardInterrupt

    monkeypatch.setattr(rlo, "fingers_at_rest", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], one_motion=False)
    assert len(ctx.client.executed) == 6 and ctx.client.lets_go == [6]  # the lift the last goal sent


def test_the_run_asked_to_stop_as_the_fingers_are_read_at_the_lift_s_top_flies_nothing_more(ctx, monkeypatch, tmp_path):
    """The orchestrator's cancel (the run's abort flag, no Ctrl+C raised) lands as the fingers are read on the
    way up (at the lift's top until 2026-12-04), before their verdict: the client's reading stops at once
    (PlannerClient.knuckle_after) and the flight with it, no verdict is reached, and the run's own handler lets
    the arm go."""
    from box_opening.runtime.abort import AbortFlag
    from box_opening.runtime.client import PlannerClient

    ctx.client._abort = AbortFlag()

    def read(after, timeout_s):
        ctx.client._abort.requested = True  # the cancel lands as the fingers are read
        return PlannerClient.knuckle_after(ctx.client, after, timeout_s)

    ctx.client.knuckle_after = read
    with pytest.raises(KeyboardInterrupt):
        _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    # the lift to the set-down (the 6th goal) cancelled as it was first polled — which the fake client does
    # just before it counts the goal sent — and nothing after it: the arm let go there
    assert len(ctx.client.executed) == 5 and ctx.client.lets_go == [5]
    rows = [json.loads(line) for f in sorted(tmp_path.glob("run-*.jsonl")) for line in open(f)]
    assert not [r for r in rows if r["leg"] in ("lift_top", "reach_grip_result")]


@pytest.mark.parametrize("one_motion", [True, False], ids=["the spot chosen ahead", "the spot chosen after the lift"])
def test_with_the_lid_held_the_same_legs_fly_to_the_same_joints_the_motion_only_ending_at_the_lift_s_top(
    monkeypatch, tmp_path, one_motion
):
    """SLIP_CHECK on or off, a lid held all the way: the same legs, the same end joints and the same carry. The
    spot chosen ahead, one execution from the close to the set-down either way (owner 2026-12-04: on, the
    fingers read as the lift and the clear fly; until then the lift's top was a stop); after the lift, on: the
    close and the lift, the fingers read standing at its top, then the clear; off: the close, the lift and the
    clear one, the carry planned while it flies. The carry's plan is made once either way, and it is the one
    flown."""

    def flown(check):
        monkeypatch.setattr(rlo, "SLIP_CHECK", check)
        (tmp_path / str(check)).mkdir()
        code, rec, _chain, rows = _full_flow(
            here, monkeypatch, tmp_path / str(check), [(BUTTON, 0.4), (UP, 9.0)], one_motion=one_motion
        )
        assert code == 0
        legs = [(n, [round(float(v), 6) for v in rec.legs[n].goal_joints]) for n in CLOSE[1:] + CARRY]
        runs = [names for names, _g in _executions(rec)]
        carries = [name for name, _at in rec.plans].count("lid:carry")
        return legs, runs, carries, (here.client.stills, here.client.reads), rows

    here = _fresh_ctx()
    on_legs, on_runs, on_carries, on_stills, rows = flown(True)
    here = _fresh_ctx()
    off_legs, off_runs, off_carries, off_stills, off_rows = flown(False)
    assert on_legs == off_legs and on_carries == off_carries == 1
    # the arm waited still for the grip's last stretch (not for its close since 2026-12-04), and, the carry
    # planned after the lift, before that plan (_choose_spot); on, the fingers read from fresh readings, never a
    # wait for a still arm: on the way up (the spot chosen ahead), else standing at the lift's top
    assert off_stills == ([4] if one_motion else [4, 6], [])
    if one_motion:
        assert on_stills[0] == [4] and on_stills[1] and set(on_stills[1]) <= {5, 6}
        assert CLOSE + CARRY in on_runs and CLOSE + CARRY in off_runs and len(on_runs) == len(off_runs)
    else:
        assert on_stills == ([4, 7], [6] * rlo.LIFT_TOP_STILL_READS)
        assert LIFTED in on_runs and CLEAR in on_runs and CLOSE in off_runs and CARRY in on_runs and CARRY in off_runs
        assert len(on_runs) == len(off_runs) + 1  # the one more stop
    assert [r for r in rows if r["leg"] == "lift_top"] and not [r for r in off_rows if r["leg"] == "lift_top"]
    # on, the grip is said held once the fingers read the lid in them — on the way up, once the one motion has
    # flown; at the lift's top, before the clear flies; off, once the whole execution has flown, as it was
    order = [r["leg"] for r in rows]
    assert order.index("lid:lift") < order.index("lift_top") < order.index("reach_grip_result")
    if one_motion:
        assert order.index("lid:clear") < order.index("lift_top")
    else:
        assert order.index("reach_grip_result") < order.index("lid:clear")
    order = [r["leg"] for r in off_rows]
    assert order.index("lid:clear") < order.index("reach_grip_result")


def test_with_the_slip_check_off_a_close_on_air_and_the_set_down_s_watch_are_as_before(ctx, monkeypatch, tmp_path):
    """SLIP_CHECK off is the owner's way back to the run as flown: the close on air ends the execution it led
    (the close, the lift, the clear and the carry handed to the runner as one), and the set-down's watch rides
    the lift, the lead of the one motion."""
    monkeypatch.setattr(rlo, "SLIP_CHECK", False)
    # (the real watch first: the run with a stand-in for it below leaves that in place)
    _code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], setdown=None)
    assert isinstance(rec.legs["lid:lift"].stop_when, rlo.SetdownContact) and rec.legs["lid:clear"].stop_when is None
    (tmp_path / "on air").mkdir()
    code, rec, _chain, _rows = _full_flow(
        _fresh_ctx(), monkeypatch, tmp_path / "on air", [(BUTTON, 0.4), (UP, 9.0)], knuckle=AIR
    )
    assert code == 1 and (CLOSE + CARRY, []) in _executions(rec)


class _Knuckle:
    """A /joint_states stream at 49 Hz whose knuckle reads `seq` in turn (the last for ever after, or with
    `cycle` round again); None in it: the stream silent from there on. `heard` counts the messages read."""

    def __init__(self, seq, cycle=False):
        self.seq, self.cycle, self.heard, self.at = list(seq), cycle, 0, 100.0

    def knuckle_after(self, after, timeout_s):
        i = self.heard % len(self.seq) if self.cycle else min(self.heard, len(self.seq) - 1)
        if self.seq[i] is None:
            return None
        self.heard += 1
        self.at = (self.at if after is None else after) + 1.0 / 49.0
        return self.seq[i], self.at


def test_the_knuckle_at_the_lift_s_top_is_judged_once_it_has_stopped_changing():
    """Fingers that lost the knob run on toward shut: the reading judged is the one they settle at,
    LIFT_TOP_STILL_READS fresh readings within GripperWait.SETTLE_TOL of the first of them — not the first
    reading, still in the band. A drift under the tolerance from one reading to the next is still a change."""
    from box_opening.runtime.driver import GripperWait

    n = rlo.LIFT_TOP_STILL_READS
    running_on = [0.41, 0.45, 0.52, 0.60, 0.68, 0.75, 0.79]
    stream = _Knuckle(running_on)
    got = rlo.fingers_at_rest(SimpleNamespace(client=stream))
    assert (got.pos, got.settled, got.closing) == (0.79, True, False)
    assert stream.heard == got.reads == len(running_on) - 1 + n  # the last reading heard n times
    assert rlo.fingers_hold(True, got.pos, (0.30, 0.55)) is False
    creep = [0.40 + 0.6 * GripperWait.SETTLE_TOL * i for i in range(4 * n)]
    got = rlo.fingers_at_rest(SimpleNamespace(client=_Knuckle(creep)))
    assert got.settled and got.pos == pytest.approx(creep[-1])  # held at the last of the list, then settled there


def _closing(rad_s, start=0.40, n=200):
    """A knuckle closing at `rad_s` from `start`, read at 49 Hz."""
    return [start + rad_s * k / 49.0 for k in range(n)]


def test_fingers_still_closing_when_the_wait_runs_out_have_not_got_the_knob():
    """A lid sliding out drags the knuckle shut slowly: at 0.1 rad/s from 0.40 it never stands still, and
    reads about 0.50 at LIFT_TOP_READ_S — in the band. Its last readings still move toward shut: closing,
    and so not held, whatever the band says of its last value."""
    got = rlo.fingers_at_rest(SimpleNamespace(client=_Knuckle(_closing(0.1))))
    assert not got.settled and got.closing and 0.30 <= got.pos <= 0.55
    assert got.reads == pytest.approx(49 * rlo.LIFT_TOP_READ_S, abs=2) and got.closing_rad > 0.003
    # a slower slide, 30 mrad/s: too fast to settle (3 mrad in 7 periods is 21 mrad/s), and 2.4 mrad across
    # the last 8 readings alone; over the whole read it is 15 mrad toward shut
    got = rlo.fingers_at_rest(SimpleNamespace(client=_Knuckle(_closing(0.03))))
    assert not got.settled and got.closing and got.pos == pytest.approx(0.43, abs=0.002)
    assert got.closing_rad == pytest.approx(0.015, abs=0.002)


def test_a_knuckle_that_only_flickers_by_a_count_is_judged_by_the_band():
    """A held lid, the knuckle alternating +-4 mrad (about a count of the gripper's report): it never
    collects LIFT_TOP_STILL_READS in a row, so it is judged at LIFT_TOP_READ_S — not closing, its last
    value in the band, held. And a flicker that only opens is no closing either."""
    got = rlo.fingers_at_rest(SimpleNamespace(client=_Knuckle([0.416, 0.424], cycle=True)))
    assert not got.settled and not got.closing and got.pos in (0.416, 0.424)
    assert got.reads == pytest.approx(49 * rlo.LIFT_TOP_READ_S, abs=2)
    assert not rlo.fingers_at_rest(SimpleNamespace(client=_Knuckle(_closing(-0.1, start=0.52)))).closing


def test_a_lid_sliding_out_at_the_lift_s_top_is_slipped_and_a_held_lid_s_flicker_is_held(
    ctx, monkeypatch, tmp_path, capsys
):
    """Through a run, read standing at the lift's top (the spot chosen after the lift: the clear hosts its
    carry's plan, which a read on the way up could not be polled through): fingers creeping shut at 0.1 rad/s,
    in the band when the wait runs out, are a slip — the fingers stopped short of shut, so they open before the
    hand backs out, and the second grip takes the lid off. A held lid's knuckle flickering +-4 mrad, read on the
    way up (the spot chosen ahead), is held: the one motion flies on to the table. (The creep read on the way
    up: LiftSlip's own test.)"""
    aims = [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, top=[_closing(0.1), None], one_motion=False)
    assert code == 0
    first = rec.events.index("lid:lift")
    assert rec.events[first + 1 : first + 2 + len(BACK_OUT)] == ["grip:open", *BACK_OUT]
    top = [r for r in rows if r["leg"] == "lift_top"][0]
    assert (top["held"], top["settled"], top["closing"]) == (False, False, True) and 0.30 <= top["knuckle"] <= 0.55
    assert "still closing toward shut" in capsys.readouterr().out
    here = _fresh_ctx()
    (tmp_path / "flicker").mkdir()
    code, rec, _chain, rows = _full_flow(
        here, monkeypatch, tmp_path / "flicker", [(BUTTON, 0.4), (UP, 9.0)], top=[[0.416, 0.424] * 40]
    )
    assert code == 0 and rec.events.count("lid:clear") == 1 and rec.events.count("place:touch") == 1
    (top,) = (r for r in rows if r["leg"] == "lift_top")
    assert (top["held"], top["settled"], top["closing"]) == (True, False, False)


def test_no_fresh_reading_within_the_bound_is_fingers_that_cannot_be_read():
    """A stream silent at the lift's top: no reading, never a value from before it, `pos` None (the
    fingers not read: held by the rule, as at the table). One that falls silent after a few readings is
    judged on those, all fresh."""
    got = rlo.fingers_at_rest(SimpleNamespace(client=_Knuckle([None])))
    assert (got.pos, got.settled, got.reads) == (None, False, 0)
    got = rlo.fingers_at_rest(SimpleNamespace(client=_Knuckle([0.41, 0.42, None])))
    assert (got.pos, got.settled, got.reads) == (0.42, False, 2)


def test_a_read_cut_short_by_a_silent_stream_tells_no_closing_from_a_count_between_its_few_readings():
    """A held lid, three readings and then silence, the last a count (4 mrad) toward shut of the first two:
    noise between three readings is not fingers closing — fewer than LIFT_TOP_STILL_READS tell no move, and
    the last fresh one is judged by the band (here in it: held). One short of that many readings, the same;
    with that many, all toward shut, the move is told."""
    n = rlo.LIFT_TOP_STILL_READS
    got = rlo.fingers_at_rest(SimpleNamespace(client=_Knuckle([0.416, 0.416, 0.420, None])))
    assert (got.pos, got.settled, got.closing, got.closing_rad, got.reads) == (0.420, False, False, None, 3)
    assert rlo.fingers_hold(True, got.pos, (0.30, 0.55)) is True
    rising = [0.40 + 0.004 * k for k in range(n)]  # each a count past the one before: never n in a row
    got = rlo.fingers_at_rest(SimpleNamespace(client=_Knuckle([*rising[: n - 1], None])))
    assert (got.closing, got.closing_rad, got.reads) == (False, None, n - 1)
    got = rlo.fingers_at_rest(SimpleNamespace(client=_Knuckle([*rising, None])))
    assert got.closing and got.reads == n and got.closing_rad == pytest.approx(0.004 * n / 2)


def test_the_fingers_hold_the_lid_where_the_knuckle_is_in_the_band_or_not_read_at_the_lift_s_top_and_the_table():
    """One rule, at the lift's top and at the table: held where the knuckle reads in the grip band, or where
    it cannot be read (nothing says the lid left); slipped where it reads outside it, either side."""
    band = (0.30, 0.55)
    for i in range(0, 1001):
        pos = 0.001 * i
        assert rlo.fingers_hold(True, pos, band) is (band[0] <= pos <= band[1]), pos
        assert rlo.fingers_hold(False, pos, band) is True
    assert rlo.fingers_hold(True, None, band) is True


def test_the_fingers_read_on_the_way_up_stop_the_flight_where_the_lid_leaves_them():
    """Owner 2026-12-04 (implement all speed-ups; run 4 stood 1.2 s at the lift's top for the read): with the carry
    planned ahead the lift flies with the clear, the carry and the set-down, and the fingers are read as the lift
    and the clear fly (LiftSlip, the execution's stop_when, one newest reading a poll). A knob held: read at every
    poll and settled in the band, nothing stopped, and nothing read once the reference reaches the carry's start;
    the knob slipping out as the lift begins: the knuckle runs on toward shut, and the first reading past the
    band's closed end stops the flight there; held at first and out of the band later on the way up: a slip
    still; a slow slide that never settles: a slip once read LIFT_TOP_READ_S, as at the lift's top, or judged
    so where the reading ends, the carry's start, from LIFT_TOP_STILL_READS readings on (fewer: the band on the
    last); no reading at all: nothing stops it, nothing says the lid left. It rides the set-down's watch, both
    asked every poll."""
    runner = SimpleNamespace(last_retime={"seg_start_fracs": [0.0, 0.1, 0.3, 0.6, 0.8]})
    band = (0.30, 0.55)

    def watch(seq, fracs=runner):
        stream = _Knuckle(seq)
        return stream, rlo.LiftSlip(SimpleNamespace(client=stream), band, fracs, 2)

    stream, slip = watch([0.42])
    assert not any(slip(p) for p in np.linspace(0.0, 0.29, 10)) and slip.held and stream.heard == 10
    assert slip(0.30) is False and slip(0.9) is False and stream.heard == 10  # the carry begins: no more read
    got = slip.record()
    assert (got["knuckle"], got["held"], got["settled"], got["reads"], got["on_the_way"]) == (
        0.42,
        True,
        True,
        10,
        True,
    )
    stream, slip = watch([0.42, 0.45, 0.52, 0.60, 0.70])
    assert [slip(p) for p in (0.0, 0.02, 0.04, 0.06, 0.08)] == [False, False, False, True, True]
    assert slip.at == 0.06 and slip.detail == "grip 0.600 vs band [0.3, 0.55] on the way up" and stream.heard == 4
    assert slip.record()["held"] is False
    stream, slip = watch([0.42] * 9 + [0.79])
    assert not any(slip(0.01 * k) for k in range(9)) and slip.held
    assert slip(0.1) is True and slip.detail.startswith("grip 0.790")
    stream, slip = watch(_closing(0.1), fracs=SimpleNamespace(last_retime=None))  # where the carry begins not known
    polls = [slip(0.001 * k) for k in range(200)]
    assert polls.index(True) == pytest.approx(49 * rlo.LIFT_TOP_READ_S, abs=2) and slip.closing_rad > 0.003
    assert slip.record()["closing"] and "still closing toward shut" in slip.detail
    stream, slip = watch(_closing(0.1))  # read 12 times before the carry begins, never settled: judged there
    assert not any(slip(0.02 * k) for k in range(12)) and not slip.held
    assert slip(0.3) is True and slip.at == 0.3 and "still closing toward shut" in slip.detail and stream.heard == 12
    stream, slip = watch([0.42, 0.425, 0.42])  # too few readings there to tell a move: the band on the last
    assert not any(slip(p) for p in (0.0, 0.1, 0.2, 0.3, 0.5)) and not slip.slipped and stream.heard == 3
    stream, slip = watch([None])
    assert not any(slip(0.01 * k) for k in range(20)) and slip.record()["knuckle"] is None and not slip.slipped
    asked = []
    stream, slip = watch([0.42])
    both = slip.riding(lambda p: asked.append(p) or p >= 0.5)
    assert [both(p) for p in (0.0, 0.2, 0.5)] == [False, False, True] and asked == [0.0, 0.2, 0.5]
    assert stream.heard == 2  # read on the way up only, the set-down's watch asked all the way


# ---- a box the press moved, followed ----------------------------------------------------------------------


def _slid(dx, dy, knob_mm):
    """The aim's press point on the box slid (dx, dy), its lid where the first aim's (BUTTON, 0.4) was."""
    return (BUTTON[0] + dx, BUTTON[1] + dy, BUTTON[2] - 0.0004 + knob_mm / 1000)


def _poses_at_looks(monkeypatch):
    """ctx.cpose and ctx.held_xy as each knob_look found them, in order."""
    real, seen = rlo.knob_look, []

    def look(node, ctx_, *rest):
        seen.append((ctx_.cpose, getattr(ctx_, "held_xy", None)))
        return real(node, ctx_, *rest)

    monkeypatch.setattr(rlo, "knob_look", look)
    return seen


def _moved_pose(c, m):
    return (c.xyz[0] + m[0], c.xyz[1] + m[1], c.xyz[2])


def test_a_box_slid_within_the_dead_band_changes_nothing_and_takes_no_second_reading(ctx, monkeypatch, tmp_path):
    """The look reads the button 12 mm from the first aim (the readings scatter, and grips have taken that):
    no confirming aim, the box where it was, the grip at the aim, as before."""
    asked = _grip_ways(monkeypatch)
    looks = _poses_at_looks(monkeypatch)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (_slid(0.012, 0.0, 9.0), 9.0)])
    assert code == 0 and "aim:reach-confirm" not in rec.events
    assert asked[0][0] == pytest.approx(BUTTON)
    ((before, held),) = looks
    assert ctx.cpose.xyz == before.xyz and ctx.held_xy == held
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert knob["move_mm"] == pytest.approx([12.0, 0.0]) and knob["shift_mm"] == pytest.approx(12.0)
    assert (knob["confirm_mm"], knob["confirmed"], knob["followed"]) == (None, None, False)


def test_a_box_the_press_slid_30_mm_is_confirmed_and_followed_and_its_lid_comes_off_where_it_is(
    ctx, monkeypatch, tmp_path, capsys
):
    """Run 1 on RAMMP 1.5 (2026-11-20 17:07): the box slid in the press and the run stopped, "the press
    MOVED the box". The wrist's two readings from the look pose agreeing (1 mm apart), the run follows the
    box: the grip goes by the aim moved by the confirmed move, and the box — every world, the no-land rings
    round where the press held the button, the lid's spot — moves by it in x and y, its height and yaw kept.
    The room judged for the box where it was is not used: the lid's spot is judged for it where it is. What
    the scene camera saw before the press stays where it was: its cloud is the same before and after the
    follow (moved by its error at the box only), though the map is made round the box where it is now."""
    asked = _grip_ways(monkeypatch)
    looks = _poses_at_looks(monkeypatch)
    maps, clouds, real_map, real_cloud = [], [], rlo.spot_map, rlo._scene_cloud

    def spot_map(ctx_, *a, **k):
        maps.append(ctx_.cpose.xyz)  # the box the map is made round
        return real_map(ctx_, *a, **k)

    def scene_cloud(ctx_, fix, *a, **k):
        got = real_cloud(ctx_, fix, *a, **k)
        clouds.append((id(fix), ctx_.cpose.xyz, None if got is None else np.array(got[0])))
        return got

    monkeypatch.setattr(rlo, "spot_map", spot_map)
    monkeypatch.setattr(rlo, "_scene_cloud", scene_cloud)
    first, again = _slid(0.030, 0.0, 9.0), _slid(0.031, 0.0, 9.0)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (first, 9.0), (again, 9.0)])
    assert code == 0, capsys.readouterr().out[-2000:]
    after = rec.events.index("aim:reach-after")
    assert rec.events[after : after + 2] == ["aim:reach-after", "aim:reach-confirm"]
    # the confirming aim asks for the regrip's agreeing hits, its prior the look's reading, its lid height
    # where the box was last seen (the look's own), not the reading's top
    assert [h for tag, h in rec.aim_hits if tag == "reach-confirm"] == [rlo.REGRIP_AIM_HITS]
    (look,) = (a for a in rec.aims if a[0] == "reach-after")
    (confirm,) = (a for a in rec.aims if a[0] == "reach-confirm")
    assert confirm[2] == pytest.approx(first[:2])
    assert confirm[1] == pytest.approx(look[1]) and confirm[1] != pytest.approx(first[2])
    m = (again[0] - BUTTON[0], again[1] - BUTTON[1])
    ((grip_at, _lid, _tilt),) = asked
    assert grip_at[:2] == pytest.approx(again[:2]) and grip_at[2] == pytest.approx(BUTTON[2])
    ((before, held),) = looks
    # the scene camera's own cloud, taken with the box where the wrist put it (the room's, before the
    # follow) and where it slid to (the spot's, after): the same points
    fix = clouds[-1][0]
    was = [p for f, at, p in clouds if f == fix and at == pytest.approx(before.xyz)]
    now = [p for f, at, p in clouds if f == fix and at == pytest.approx(ctx.cpose.xyz)]
    assert was and now and was[-1] is not None
    assert now[-1] == pytest.approx(was[-1])
    assert ctx.cpose.xyz == pytest.approx(_moved_pose(before, m)) and ctx.cpose.yaw == before.yaw
    assert ctx.held_xy == pytest.approx((held[0] + m[0], held[1] + m[1]))
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert knob["move_mm"] == pytest.approx([30.0, 0.0]) and knob["confirm_mm"] == pytest.approx([31.0, 0.0])
    assert (knob["confirmed"], knob["followed"], knob["stop"]) == (True, True, None)
    # no room judged while the press flew (2026-12-03): the spot is judged on a map made for where the box is
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["room_s"] is None
    assert maps and all(at == pytest.approx(ctx.cpose.xyz) for at in maps)
    out = capsys.readouterr().out
    assert "FOLLOWING THE BOX: after press 1 the wrist's two readings from the look pose put it 31 mm" in out
    assert "[+31, +0] mm in the arm's x and y" in out and "STOP" not in out


@pytest.mark.parametrize("again_mm", [0, 20], ids=["it stays", "it slides again"])
def test_a_flush_knob_on_a_box_that_slid_is_pressed_once_more_where_the_box_is_now(
    ctx, monkeypatch, tmp_path, again_mm
):
    """The box slid 30 mm, the knob still flush: the press once more is solved onto the button moved by the
    confirmed move. The look after it is judged against the confirmed reading, not the first aim: where the
    box stayed it reads a move of 0 and goes on to the grip, no second confirm; where the second press slid
    it 20 mm more, that move — from its own baseline, not 50 from the first aim — is confirmed and followed."""
    solved, real = [], rp.solve_way_in

    def solve_way_in(ctx_, cfg_, b, *a, **k):
        solved.append(tuple(b))
        return real(ctx_, cfg_, b, *a, **k)

    monkeypatch.setattr(rp, "solve_way_in", solve_way_in)
    asked = _grip_ways(monkeypatch)
    looks = _poses_at_looks(monkeypatch)
    slid = _slid(0.030, 0.0, 1.5)
    up = _slid(0.030 + again_mm / 1000, 0.0, 9.0)
    aims = [(BUTTON, 0.4), (_slid(0.030, 0.0, 2.0), 2.0), (slid, 1.5), (slid, 1.5), (up, 9.0)]
    if again_mm:
        aims.append((up, 9.0))
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 0 and rec.events.count("depth:press") == 2
    assert rec.events.count("aim:reach-confirm") == (2 if again_mm else 1)
    assert solved[-1][:2] == pytest.approx(slid[:2]) and solved[-1][2] == pytest.approx(solved[0][2])
    knobs = [r for r in rows if r["leg"] == "reach_knob"]
    assert [k["followed"] for k in knobs] == [True, bool(again_mm)]
    assert knobs[1]["shift_mm"] == pytest.approx(again_mm, abs=1e-6)
    assert asked[0][0][:2] == pytest.approx(up[:2])
    (first, _h1), (second, _h2) = looks
    total = (up[0] - BUTTON[0], up[1] - BUTTON[1])
    assert ctx.cpose.xyz == pytest.approx(_moved_pose(first, total))
    assert second.xyz == pytest.approx(_moved_pose(first, (0.030, 0.0)))


def _sighted(monkeypatch, sighted):
    """fly_press_way_in flying today's way in, its first press's sight followed to `sighted` (x, y)."""
    flown = []

    def fly(ctx_, cfg, runner, way, legs, top_z, eyes=None, lookahead=None):
        out = rp.fly_way_in(ctx_, runner, legs, way.stroke, top_z, lookahead=lookahead)
        flown.append(1)
        if len(flown) == 1:
            way.sighted = sighted
        return out

    monkeypatch.setattr(rp, "fly_press_way_in", fly)


def test_a_box_that_slid_after_a_followed_sight_is_gripped_at_the_confirmed_reading(ctx, monkeypatch, tmp_path):
    """The first press's sight followed 12 mm out, then the box slid 30 mm in the press: the grip goes to the
    wrist's confirmed reading, the button's height kept — the sight's correction of the aim is not carried
    across the follow (the readings cannot tell a move before the sight from one after it)."""
    sighted = (BUTTON[0] + 0.012, BUTTON[1] - 0.003)
    _sighted(monkeypatch, sighted)
    asked = _grip_ways(monkeypatch)
    slid, again = _slid(0.030, 0.010, 9.0), _slid(0.031, 0.011, 9.0)
    code, _rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (slid, 9.0), (again, 9.0)])
    assert code == 0
    ((grip_at, _lid, _tilt),) = asked
    assert grip_at[:2] == pytest.approx(again[:2]) and grip_at[2] == pytest.approx(BUTTON[2])
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert knob["followed"] is True and knob["confirm_mm"] == pytest.approx([31.0, 11.0])


def test_a_sighted_press_on_a_box_inside_the_dead_band_is_gripped_at_the_sighted_place(ctx, monkeypatch, tmp_path):
    """The sight followed 12 mm out and the look reads the box 8 mm from the first aim: nothing is followed,
    and the grip goes where the sight saw the button."""
    sighted = (BUTTON[0] + 0.012, BUTTON[1] - 0.003)
    _sighted(monkeypatch, sighted)
    asked = _grip_ways(monkeypatch)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (_slid(0.008, 0.0, 9.0), 9.0)])
    assert code == 0 and "aim:reach-confirm" not in rec.events
    ((grip_at, _lid, _tilt),) = asked
    assert grip_at[:2] == pytest.approx(sighted)
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert knob["followed"] is False


@pytest.mark.parametrize(
    "confirm, said",
    [
        (
            None,
            "the press MOVED the box 30 mm ([+30, +0] mm), and the wrist's second reading after it finds no "
            "button (no circle) — the box may still be moving",
        ),
        (
            _slid(0.048, 0.0, 9.0),
            "the press MOVED the box, but the wrist's two readings of the button after it do not agree: "
            "[+30, +0] mm, then [+48, +0] mm from where it was seen, 18 mm apart (more than 15) — the box may "
            "still be moving",
        ),
    ],
    ids=["finds none", "18 mm apart"],
)
def test_a_slid_box_the_second_reading_does_not_confirm_stops_the_run_with_both_readings(
    ctx, monkeypatch, tmp_path, capsys, confirm, said
):
    """The second aim finds no button, or one 18 mm from the first reading (more than depth_press.SLIDE_OK_M,
    the same place as far as a grip is concerned): the box may still be moving — STOP, home from the look
    pose, nothing gripped, the readings in the reason (which the node reads as box_moved)."""
    looks = _poses_at_looks(monkeypatch)
    aims = [(BUTTON, 0.4), (_slid(0.030, 0.0, 9.0), 9.0), None if confirm is None else (confirm, 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 1 and rec.events[-3:] == ["aim:reach-after", "aim:reach-confirm", "home"]
    assert not any(e.startswith("grip:") for e in rec.events)
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert knob["stop"].startswith(said) and (knob["confirmed"], knob["followed"]) == (False, False)
    ((before, _held),) = looks
    assert ctx.cpose.xyz == before.xyz  # nothing followed
    assert ("STOP: " + said) in capsys.readouterr().out


def test_a_confirmed_move_past_the_regrip_limit_stops_the_run_naming_the_distance_and_the_limit(
    ctx, monkeypatch, tmp_path, capsys
):
    """The limit is judged on the confirmed move, printed to a tenth (a stop at 40.1 mm does not read
    "40 mm, farther than the 40 mm")."""
    far = _slid(0.0451, 0.0, 9.0)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (far, 9.0), (far, 9.0)])
    assert code == 1 and rec.events[-3:] == ["aim:reach-after", "aim:reach-confirm", "home"]
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert (knob["confirmed"], knob["followed"]) == (True, False)
    assert rlo.REGRIP_MAX_M == 0.040
    assert (
        "STOP: the press MOVED the box 45.1 mm, farther than the 40 mm a moved box is followed — check it is "
        "still standing on the table" in capsys.readouterr().out
    )


@pytest.mark.parametrize("look_mm, confirm_mm", [(38, 43), (43, 38)], ids=["confirm past", "confirm within"])
def test_the_regrip_limit_is_judged_on_the_confirmed_move_not_the_looks_reading(
    ctx, monkeypatch, tmp_path, capsys, look_mm, confirm_mm
):
    """The look reads 38 mm and the confirm 43: STOP on the limit, 43.0 mm. The look reads 43 and the confirm
    38: the box is followed by 38, the confirm's."""
    asked = _grip_ways(monkeypatch)
    looks = _poses_at_looks(monkeypatch)
    first, again = _slid(look_mm / 1000, 0.0, 9.0), _slid(confirm_mm / 1000, 0.0, 9.0)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (first, 9.0), (again, 9.0)])
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    ((before, _held),) = looks
    if confirm_mm > 40:
        assert code == 1 and knob["followed"] is False and not asked
        assert "STOP: the press MOVED the box 43.0 mm, farther than the 40 mm" in capsys.readouterr().out
        assert ctx.cpose.xyz == before.xyz
    else:
        assert code == 0 and knob["followed"] is True
        assert asked[0][0][:2] == pytest.approx(again[:2])
        assert ctx.cpose.xyz == pytest.approx(_moved_pose(before, (0.038, 0.0)))


def test_a_box_that_slid_and_whose_lid_dropped_is_confirmed_then_stops_as_a_moved_box(ctx, monkeypatch, tmp_path):
    """The button 30 mm off and the lid read 12 mm lower: the reading is confirmed first; the confirmed move
    past the dead band and the lid BOX_LIFTED_M off stops the run on "the press MOVED the box ..., and its
    lid", which the node classes box_moved as it did any slide before the follow — not the lower-case lid
    stop, nothing followed."""
    looks = _poses_at_looks(monkeypatch)
    low = (BUTTON[0] + 0.030, BUTTON[1], BUTTON[2] - 0.0004 - 0.012 + 0.0009)
    aims = [(BUTTON, 0.4), (low, 0.9), (low, 0.9), (low, 0.9)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 1 and rec.events[-3:] == ["aim:reach-after", "aim:reach-confirm", "home"]
    assert not any(e.startswith("grip:") for e in rec.events)
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert knob["stop"].startswith("the press MOVED the box 30 mm, and its lid -12 mm") and knob["followed"] is False
    ((before, _held),) = looks
    assert ctx.cpose.xyz == before.xyz


def test_a_look_past_the_dead_band_whose_confirm_comes_back_within_it_follows_nothing(ctx, monkeypatch, tmp_path):
    """The look reads 18 mm (a scattered reading), the confirm 8: the box stayed — no follow, no stop, the
    grip where it always went, the verdicts judged on the confirmed 8 mm."""
    asked = _grip_ways(monkeypatch)
    looks = _poses_at_looks(monkeypatch)
    aims = [(BUTTON, 0.4), (_slid(0.018, 0.0, 9.0), 9.0), (_slid(0.008, 0.0, 9.0), 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 0 and rec.events.count("aim:reach-confirm") == 1
    assert asked[0][0] == pytest.approx(BUTTON)
    ((before, held),) = looks
    assert ctx.cpose.xyz == before.xyz and ctx.held_xy == held
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert (knob["confirmed"], knob["followed"], knob["stop"]) == (True, False, None)
    assert knob["shift_mm"] == pytest.approx(8.0)


def test_a_scattered_look_on_a_released_lid_with_a_flush_knob_stops_as_for_a_box_that_stayed(
    ctx, monkeypatch, tmp_path
):
    """The box stayed; the look's first reading scattered 17 mm, the lid read 6 mm up, the knob flush; the
    confirm reads 3 mm. Judged on the confirmed move, the lid rose with the knob not up: the run stops
    (a released lid is not pressed again), as it did before the follow."""
    risen = (BUTTON[0] + 0.017, BUTTON[1], BUTTON[2] - 0.0004 + 0.006 + 0.0009)
    flush = (BUTTON[0] + 0.003, BUTTON[1], BUTTON[2] - 0.0004 + 0.006 + 0.0009)
    aims = [(BUTTON, 0.4), (risen, 0.9), (risen, 0.9), (flush, 0.9)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 1 and rec.events.count("depth:press") == 1 and "aim:reach-confirm" in rec.events
    assert not any(e.startswith("grip:") for e in rec.events)
    (knob,) = (r for r in rows if r["leg"] == "reach_knob")
    assert "the lid rose +6 mm (released) but its knob is not up" in knob["stop"] and knob["followed"] is False


@pytest.mark.parametrize("off_mm, rekeyed", [(25.0, True), (8.0, False)])
def test_a_re_aim_after_a_grip_on_air_grips_at_the_knob_and_rekeys_a_box_moved_past_the_dead_band(
    ctx, monkeypatch, tmp_path, off_mm, rekeyed
):
    """The re-aim after a close on air finds the knob `off_mm` from where the box was last seen: the second
    grip goes there, as flown; 25 mm off, past depth_press.SLIDE_OK_M, the box is followed too (the lid's
    set-down planned round it where it is), 8 mm off it is not."""
    asked = _grip_ways(monkeypatch)
    looks = _poses_at_looks(monkeypatch)
    nudged = (BUTTON[0] + off_mm / 1000, BUTTON[1], BUTTON[2] + 0.009)
    code, _rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0), (nudged, 9.0)], knuckle=[AIR, KNOB_ON]
    )
    assert code == 0
    (_first, _l1, _t1), (second, _l2, _t2) = asked
    assert second[:2] == pytest.approx(nudged[:2])
    (note,) = (r for r in rows if r["leg"] == "reach_regrip")
    assert note["shift_mm"] == pytest.approx(off_mm) and note["followed"] is rekeyed
    ((before, _held),) = looks
    want = _moved_pose(before, (off_mm / 1000, 0.0)) if rekeyed else before.xyz
    assert ctx.cpose.xyz == pytest.approx(want)


def test_a_re_aim_after_a_followed_sight_grips_at_the_re_aim(ctx, monkeypatch, tmp_path):
    """The sight stood 12 mm from the aim and the first grip went there, on air; the re-aim reads the knob
    2 mm from where the look pose last saw it: the second grip goes to the re-aim's own x and y (the
    camera's own reading, not the sight's estimate moved), its stop judged on the 2 mm from where the box
    was last seen, the box not re-keyed; the note's shift_mm is still from where the first grip went (10)."""
    sighted = (BUTTON[0] + 0.012, BUTTON[1])
    _sighted(monkeypatch, sighted)
    asked = _grip_ways(monkeypatch)
    reaim = (BUTTON[0] + 0.002, BUTTON[1], BUTTON[2] + 0.009)
    code, _rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0), (reaim, 9.0)], knuckle=[AIR, KNOB_ON]
    )
    assert code == 0
    (first, _l1, _t1), (second, _l2, _t2) = asked
    assert first[:2] == pytest.approx(sighted)
    assert second[:2] == pytest.approx(reaim[:2])
    (note,) = (r for r in rows if r["leg"] == "reach_regrip")
    assert note["shift_mm"] == pytest.approx(10.0) and note["move_mm"] == pytest.approx([2.0, 0.0])
    assert note["followed"] is False


def test_a_box_nudged_before_the_press_is_gripped_at_the_confirmed_reading_the_first_time(ctx, monkeypatch, tmp_path):
    """The box stood 20 mm from the first aim before the press: the sight followed it there; the look then
    reads the same 20 mm against the first aim and the confirm agrees. The readings cannot tell a move before
    the sight from one after it; the follow puts the grip at the confirmed reading, not at the sighted button
    moved again (40 mm from the aim, a pad on the knob's top): the first grip closes on the knob, and no
    second is needed."""
    sighted = (BUTTON[0] + 0.020, BUTTON[1])
    _sighted(monkeypatch, sighted)
    asked = _grip_ways(monkeypatch)
    there = _slid(0.020, 0.0, 9.0)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (there, 9.0), (there, 9.0)])
    assert code == 0 and rec.events.count("grip:close") == 1
    ((first, _lid, _tilt),) = asked
    assert first[:2] == pytest.approx(there[:2]) and first[2] == pytest.approx(BUTTON[2])
    assert not [r for r in rows if r["leg"] == "reach_regrip"]


@pytest.mark.parametrize("reaim_mm, grips", [(45, False), (-32, True)], ids=["45 from seen", "32 from seen"])
def test_the_regrips_stop_is_judged_on_the_move_from_where_the_box_was_last_seen(
    ctx, monkeypatch, tmp_path, capsys, reaim_mm, grips
):
    """After a followed sight 12 mm out, the first grip went 12 mm from where the look saw the box. The
    re-aim's limit is judged reading against reading: one 45 mm out is 33 mm from the grip but 45 from where
    the box was last seen — STOP. One 32 mm the other way is 44 mm from the grip but 32 from where it was
    seen: gripped there, the box re-keyed by 32, within the limit."""
    _sighted(monkeypatch, (BUTTON[0] + 0.012, BUTTON[1]))
    asked = _grip_ways(monkeypatch)
    looks = _poses_at_looks(monkeypatch)
    reaim = (BUTTON[0] + reaim_mm / 1000, BUTTON[1], BUTTON[2] + 0.009)
    code, _rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0), (reaim, 9.0)], knuckle=[AIR, KNOB_ON]
    )
    (note,) = (r for r in rows if r["leg"] == "reach_regrip")
    assert note["shift_mm"] == pytest.approx(abs(reaim_mm - 12.0))  # from where the first grip went
    assert note["move_mm"] == pytest.approx([float(reaim_mm), 0.0])
    ((before, _held),) = looks
    if grips:
        assert code == 0 and len(asked) == 2 and asked[1][0][:2] == pytest.approx(reaim[:2])
        assert note["followed"] is True
        assert ctx.cpose.xyz == pytest.approx(_moved_pose(before, (reaim_mm / 1000, 0.0)))
    else:
        assert code == 1 and len(asked) == 1 and note["outcome"] == "home" and note["followed"] is False
        out = capsys.readouterr().out
        assert "sees the button 45 mm from where the box was last seen from the look pose — the box moved" in out
        assert ctx.cpose.xyz == before.xyz


def test_following_moves_the_box_and_what_is_keyed_to_it_in_x_and_y_only():
    """follow_box: `seen` moved by the move in x and y, its height kept, and `at` that same reading at its
    own height (a sight's correction in `at` is not carried across); ctx.cpose moved, its height and yaw
    kept; ctx.held_xy moved where it is set; the home planned round the box where it was dropped."""
    from box_opening.models.container import ContainerPose

    ctx = SimpleNamespace(
        cpose=ContainerPose(xyz=(0.60, -0.50, 0.28), yaw=0.3), held_xy=(0.61, -0.49), home_ahead=["home"]
    )
    m = (0.021, -0.013)
    at, seen = rlo.follow_box(ctx, m, (0.70, -0.55, 0.40), (0.69, -0.56, 0.41), "x")
    assert seen == pytest.approx((0.711, -0.573, 0.41)) and at == pytest.approx((0.711, -0.573, 0.40))
    assert ctx.cpose.xyz == pytest.approx((0.621, -0.513, 0.28)) and ctx.cpose.yaw == 0.3
    assert ctx.held_xy == pytest.approx((0.631, -0.503)) and ctx.home_ahead is None
    # the scene camera's error at the box is what it was before the follows: their sum is kept on the pose
    fix = SimpleNamespace(pose=ContainerPose(xyz=(0.59, -0.52, 0.28), yaw=0.3))
    assert rlo.scene_error_xy(ctx, fix) == pytest.approx((0.01, 0.02))
    rlo.follow_box(ctx, (-0.004, 0.009), at, seen, "x")
    assert ctx.cpose.followed == pytest.approx((0.017, -0.004))
    assert rlo.scene_error_xy(ctx, fix) == pytest.approx((0.01, 0.02))
    bare = SimpleNamespace(cpose=ContainerPose(xyz=(0.6, -0.5, 0.28), yaw=0.0), held_xy=None, home_ahead=None)
    rlo.follow_box(bare, m, (0.7, -0.5, 0.4), (0.7, -0.5, 0.4), "x")
    assert bare.held_xy is None


def test_a_button_the_wrist_no_longer_finds_after_the_press_is_gripped_for_not_pressed_again(
    ctx, monkeypatch, tmp_path, capsys
):
    """2026-11-12, flatbot, twice: the button popped, the finder (a flat disc at the lid's height) lost it once it
    stood up, and both runs stopped there with the box open. Where it was pressed is known and the fingers tell a
    knob from air: the run goes on to the grip, and never presses a knob it could not judge."""
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), None, None])
    assert rec.events.count("depth:press") == 1
    after = rec.events[rec.events.index("aim:reach-after") :]
    assert after[:2] == ["aim:reach-after", "aim:reach-after"] and "grip:close" in after, rec.events
    assert code == 0 and rec.events[-1] == "home"
    assert "the knob is not judged after press 1" in capsys.readouterr().out


def test_an_open_box_has_its_lid_taken_off_unpressed(ctx, monkeypatch, tmp_path, capsys):
    """The aim reads the knob up before anything is pressed: pressing it
    would shut the box. The full run takes the lid off from the look pose,
    no stroke flown."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(UP, 9.0)])
    assert code == 0
    assert rec.events == ["reach:look", "aim:reach-aim", *GRIP, *CLOSE, *CARRY, *HOME]
    assert [(r["button_above_lid_mm"], r["opened"]) for r in rows if r["leg"] == "open_box"] == [(9.0, True)]
    (grip,) = (r for r in rows if r["leg"] == "reach_grip")
    assert grip["lid_z"] == pytest.approx(BUTTON[2])  # the scene's top, above the aim's knob less its height
    assert "ALREADY OPEN" in capsys.readouterr().out
    runs = [names for names, _g in _executions(rec)]
    assert GRIP not in runs and GRIP[:-1] in runs and ["grip:down"] in runs  # its last stretch on its own
    assert rec.legs["grip:down"].stop_when is not None  # ... and watched
    (watched,) = (r for r in rows if r["leg"] == "grip_watch")
    assert (watched["attempt"], watched["from_press"], watched["met"]) == (1, False, False)


def test_an_open_box_s_grip_on_air_is_tried_once_more_at_the_knob_aimed_at_again(ctx, monkeypatch, tmp_path):
    """The open box's lid, taken off unpressed (reach_press._reach_press
    calls take_lid_off itself), gets the same one retry after a close on
    air: the re-aim from the look pose, the second grip there."""
    asked = _grip_ways(monkeypatch)
    again = (UP[0] + 0.011, UP[1], UP[2])
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(UP, 9.0), (again, 9.0)], knuckle=[AIR, KNOB_ON])
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *GRIP,
        *CLOSE,
        *CARRY,
        *BACK_OUT,
        "aim:reach-regrip",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    assert [b[:2] for b, _lid, _tilt in asked] == [pytest.approx(UP[:2]), pytest.approx(again[:2])]


def test_with_press_only_an_open_box_still_stops_the_run(ctx, monkeypatch, tmp_path):
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(UP, 9.0)], press_only=True)
    assert code == 1 and rec.events == ["reach:look", "aim:reach-aim", "home"]


def test_a_knob_read_between_flush_and_up_then_flush_is_pressed(ctx, monkeypatch, tmp_path):
    """The look reads the knob 4.4 mm up (the highest flush button on
    record), the second aim from the same pose 1.0: shut, pressed — on the
    second aim's button."""
    aims = [(BUTTON, 4.4), (BUTTON, 1.0), (UP, 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        "aim:reach-recheck",
        *WAY_IN,
        "hold",
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    (call,) = (r for r in rows if r["leg"] == "knob_call")
    assert (call["reads_mm"], call["call"], call["pressed"]) == ([4.4, 1.0], "shut", True)
    assert not [r for r in rows if r["leg"] == "open_box"]


@pytest.mark.parametrize(
    "aims, call",
    [
        ([(BUTTON, 4.4), (UP, 5.0)], "band"),  # in between twice: taken for open
        ([(BUTTON, 5.6), None], "band"),  # the second aim finds no button: the first reading stands
        ([(BUTTON, 5.0), (UP, 8.0)], "open"),
    ],
    ids=["in between twice", "no second reading", "then up"],
)
def test_a_knob_not_read_flush_on_a_second_look_is_not_pressed_and_its_lid_comes_off(
    ctx, monkeypatch, tmp_path, capsys, aims, call
):
    """The wrist study of 2026-11-05 (I-Y2, M17, H5): one tilted look at
    6.0 mm read popped knobs 5.0-9.7 mm, and an open box read shut was
    pressed shut 16 % of the time. Between 3.0 and 6.0 mm the wrist aims
    once more; still not flush, the box is not pressed: the full run takes
    its lid off as an open box's, from the look pose, no stroke flown."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 0
    assert rec.events == ["reach:look", "aim:reach-aim", "aim:reach-recheck", *GRIP, *CLOSE, *CARRY, *HOME]
    assert "depth:press" not in rec.events
    deciding = aims[1] or aims[0]
    (note,) = (r for r in rows if r["leg"] == "knob_call")
    assert (note["looks"], note["call"], note["pressed"]) == (2, call, False)
    assert note["reads_mm"] == [a[1] for a in aims if a is not None]
    assert [(r["button_above_lid_mm"], r["opened"], r["call"]) for r in rows if r["leg"] == "open_box"] == [
        (deciding[1], True, call)
    ]
    out = capsys.readouterr().out
    assert ("NOT CALLED SHUT" in out) == (call == "band") and ("ALREADY OPEN" in out) == (call == "open")


def test_with_press_only_a_knob_read_between_flush_and_up_twice_stops_the_run(ctx, monkeypatch, tmp_path, capsys):
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 4.4), (BUTTON, 3.5)], press_only=True)
    assert code == 1 and rec.events == ["reach:look", "aim:reach-aim", "aim:reach-recheck", "home"]
    assert "STOP: the knob reads 4.4 then 3.5 mm above its lid — neither flush (below 3) nor up (6" in (
        capsys.readouterr().out
    )


def test_a_knob_whose_height_no_look_reads_before_the_press_is_not_pressed(ctx, monkeypatch, tmp_path, capsys):
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, None), (BUTTON, None)])
    assert code == 1 and rec.events == ["reach:look", "aim:reach-aim", "aim:reach-recheck", "home"]
    (note,) = (r for r in rows if r["leg"] == "knob_call")
    assert (note["reads_mm"], note["call"], note["pressed"]) == ([None, None], "unread", False)
    assert "STOP: the wrist read no height for the knob on two looks" in capsys.readouterr().out


# ---- home, planned from the look pose while the way back flies -----------------

# the aim after a press that moved the box 20 mm (the confirming aim, with no aim left, finds none: a stop)
MOVED = (BUTTON[0] + 0.02, BUTTON[1], BUTTON[2] + 0.009)
NOT_UP_TWICE = [(BUTTON, 0.4), (BUTTON, 2.0), (BUTTON, 1.5), (BUTTON, 2.8), (BUTTON, 2.5)]  # flush: under 3.0


def _home_plans(monkeypatch, refuse=()):
    """reach_press._home_legs with each call kept as (where it plans home
    from — None: where the arm stands —, the legs it returned, None where
    refused); the calls numbered in `refuse` (the first is 1) refused, as
    the planner can."""
    real, plans = rp._home_legs, []

    def home_legs(ctx_, cfg_, start=None):
        at = None if start is None else [float(v) for v in start]
        if len(plans) + 1 in refuse:
            plans.append((at, None))
            raise RuntimeError("planning failed for home: MotionGenStatus.TRAJOPT_FAIL")
        plans.append((at, real(ctx_, cfg_, start=start)))
        return plans[-1][1]

    monkeypatch.setattr(rp, "_home_legs", home_legs)
    return plans


@pytest.mark.parametrize(
    "aims, presses, grip_way",
    [
        ([(BUTTON, 0.4), (MOVED, 9.0)], 1, True),
        (NOT_UP_TWICE, 2, True),
        ([(BUTTON, 0.4), (UP, 9.0)], 1, False),
    ],
    # (a button not found after the press is no stop since 2026-11-12: the run goes on to the grip)
    ids=["the box moved", "not up after the second press", "no way down to the knob"],
)
def test_a_stop_at_the_look_pose_flies_the_home_planned_while_the_way_back_flew(
    ctx, monkeypatch, tmp_path, aims, presses, grip_way
):
    """2026-10-28 16:15:35 and 16:16:09: the knob looked at, the run
    stopped, and the arm stood 0.21 and 0.23 s at the look pose while home
    was planned. Home is planned from the look pose while each way back
    flies — a second press's from where its own ends — and the stop flies
    the last: no planner call at rest. So does a knob up that no way down
    to it reaches: the arm has not left the look pose."""
    if not grip_way:
        monkeypatch.setattr(rlo, "solve_grip_way", lambda *a, **k: (None, "no straight-down hand reaches the knob"))
    plans = _home_plans(monkeypatch)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 1 and rec.events[-1] == "home"
    backs = [i + 1 for i, e in enumerate(rec.events) if e == "reach:slide-out"]  # where each way back's legs end
    assert len(backs) == presses
    # each home planned while a way back flew (the record then ended with its legs), none since
    assert [at for name, at in rec.plans if name == "home"] == backs
    assert [at is not None for at, _legs in plans] == [True] * presses
    assert plans[-1][0] == pytest.approx(rec.legs["reach:slide-out"].goal_joints)  # from where the last ends
    assert rec.legs["home"] is plans[-1][1][-1]
    (ahead,) = (r for r in rows if r["leg"] == "home_ahead")
    assert ahead["flown"] is True and ahead["off_rad"] == pytest.approx(0.0)


def test_the_set_down_is_cut_where_the_lid_meets_the_table(ctx, monkeypatch, tmp_path, capsys):
    """Owner 2026-11-02: the arm "presses the lid down onto the table
    waaaaaaay too hard ... the lid should just be let go of when it's ~1 cm
    above the table". The lift-to-set-down execution's lead carries a
    SetdownContact that cuts the touch where the lid meets the table
    (SETDOWN_FROM_CONTACT), and the reach_setdown row says what it saw. Here
    the real watch, and a client that reports no flight: nothing watched, so
    nothing says the lid met the table, and (owner 2026-11-17) the fingers
    do not open there."""
    from box_opening.tasks.press_contact import PressContact

    assert rlo.SETDOWN_FROM_CONTACT is True
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], setdown=None)
    lead = rec.legs["lid:lift"]  # the one motion's lead from the close: lift, clear, carry, down, touch
    watch = lead.stop_when.inner  # (the fingers read on the way up ride it too: LiftSlip)
    assert isinstance(watch, rlo.SetdownContact) and isinstance(watch, PressContact)
    assert isinstance(lead.stop_when.slip, rlo.LiftSlip) and rec.legs["lid:clear"].stop_when is None
    assert watch.cut is True and watch.final
    (sd,) = (r for r in rows if r["leg"] == "reach_setdown")
    assert sd["contact"]["cut_on"] is True and sd["contact"]["watched"] is False and sd["contact"]["met"] is False
    assert sd["credible"] is False and sd["contact"]["verdict"] == "never"
    assert code == 1 and "place:open" not in rec.events
    out = capsys.readouterr().out
    assert "the set-down was not watched" in out
    # ... nor is the lid taken on to another spot (owner 2026-11-19: "it should keep trying spots"): a
    # set-down that was not watched says nothing of its spot, and the next would fly as blind. The box
    assert (
        rec.events.count("place:touch") == 1 and "no other spot is tried: a set-down that could not be watched" in out
    )
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")


@pytest.mark.parametrize("felt", ["never", "held"])
def test_a_set_down_that_felt_no_table_keeps_the_lid_and_takes_it_on_to_another_spot(
    ctx, monkeypatch, tmp_path, capsys, felt
):
    """Owner 2026-11-17: "the first run, the arm dropped the lid off the table": the fingers open only
    where the watch felt the lid meet the table (SetdownContact.credible). And 2026-11-19, asked whether
    a set-down that feels no table should put the lid back on the box or try another spot first: "it
    should keep trying spots, assume tere will always be a spot for the lid". The touch ended and
    nothing was felt, or something held the lid up well above the table: the lid is NOT let go and NOT
    taken back to the box. Up with it the way the retreat goes, the fingers shut; that spot and the
    lid's own footprint round it set aside; the next spot chosen by the same rules; carried there and
    set down the same watched way — here that one feels the table, and the run ends as any good run:
    exit 0, the lid on the table at the second spot, said."""
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=[felt, "met"]
    )
    assert code == 0
    after = rec.events[rec.events.index("place:touch") + 1 :]
    # never back over the box, never onto it, and no wrist look before the next spot (owner 2026-12-03)
    assert after == ["lid:back-up", *CARRY, *HOME]
    assert not [r for r in rows if r["leg"] in ("lid_put_back", "lid_look_again")]
    # the way back up is the retreat's own line from where the arm stands, the fingers shut: no hold for them
    assert rec.legs["lid:back-up"].start_hold_s == 0.0 and rec.legs["lid:back-up"].gains == dp.COMPLIANT_GAINS
    (first, how1), (second, how2) = rec.setdowns
    assert (how1, how2) == (felt, "met")
    # off the footprint that was left: the lid's own where nothing was felt; the lid's and the hand's (its
    # farthest corner 99 mm from the tool, whichever way it turns next) where something held the lid up
    apart = max(ctx.model.lid_dims[:2]) if felt == "never" else 2 * rlo.HAND_REACH_M
    assert rlo.HAND_REACH_M == pytest.approx(0.0986, abs=1e-4)
    assert math.hypot(second.xyz[0] - first.xyz[0], second.xyz[1] - first.xyz[1]) >= apart - 1e-9
    assert ctx.lid_at is ctx.lid_drop is second  # where the lid lies: the spot that took it
    sd = [(r["spot"], r["credible"], r["contact"]["verdict"]) for r in rows if r["leg"] == "reach_setdown"]
    assert sd == [(1, False, felt), (2, True, None)]
    (left,) = (r for r in rows if r["leg"] == "lid_spot_left")
    assert (left["spot"], left["verdict"], left["next"], left["why_the_box"]) == (1, felt, "another spot", None)
    assert left["xyz"] == pytest.approx(list(first.xyz), abs=1e-4) and left["time_left_s"] is None  # nothing times it
    spots = [r for r in rows if r["leg"] == "lid_spot"]
    assert [r["spot"] for r in spots] == [1, 2] and spots[1]["xyz"] == pytest.approx(list(second.xyz), abs=1e-4)
    assert [(s["spot"], s["verdict"]) for s in spots[1]["left"]] == [(1, felt)] and spots[1]["searched"] == [
        "the tiers"
    ]
    assert spots[1]["table"]["aside"] >= 1  # the spots within the lid's footprint of the first were passed over
    out = capsys.readouterr().out
    assert "SET-DOWN: no table felt at spot 1, [%.2f, %.2f] — " % (first.xyz[0], first.xyz[1]) in out
    assert "the lid is not let go: up with it and on to another spot" in out and "back onto the box" not in out
    assert "; spot 2 of this run, after spot 1 at [%.2f, %.2f]: " % (first.xyz[0], first.xyz[1]) in out
    assert "SPOT 2, ONE MOTION: lid:carry, place:down, place:touch — to [" in out
    assert out.count("SET-DOWN CONTACT") == 1 and out.count("RELEASE as the retreat starts") == 1
    assert "DONE — box open, lid on the table at [%.2f, %.2f]" % (second.xyz[0], second.xyz[1]) in out
    assert "spot 2 of this run (no table was felt at the 1 before it)" in out and out.rstrip().endswith("arm home")


def test_a_set_down_that_could_not_be_watched_is_not_tried_elsewhere_and_the_lid_goes_back_on_the_box(
    ctx, monkeypatch, tmp_path, capsys
):
    """The watch failed: that says nothing of the spot, and a set-down at the next would fly as blind —
    its touch to its planned end, 8 mm under the plan, with nothing watching for the table. No other
    spot is tried: the lid is NOT let go; back up with it the way the retreat goes, back over the box,
    down onto it, the fingers open there, the hand off the knob, home — the one place known to take
    the lid. Exit 1, and the run says the lid is back on the box, and why no other spot was tried."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], setdown="failed")
    assert code == 1 and "place:open" not in rec.events and "place:retreat" not in rec.events
    after = rec.events[rec.events.index("place:touch") + 1 :]
    assert after == ["lid:back-up", "lid:back-over", "lid:put-back", "lid:release", "lid:rise-off", "home"]
    # the way back up is the retreat's own line from where the arm stands, the fingers shut: no hold for them
    assert rec.legs["lid:back-up"].start_hold_s == 0.0 and rec.legs["lid:back-up"].gains == dp.COMPLIANT_GAINS
    (sd,) = (r for r in rows if r["leg"] == "reach_setdown")
    assert sd["credible"] is False and sd["kept"] is True and sd["contact"]["verdict"] == "failed"
    (back,) = (r for r in rows if r["leg"] == "lid_put_back")
    assert back["ok"] is True and back["why"].startswith("the set-down felt no table (")
    assert not [r for r in rows if r["leg"] == "lid_spot_left"]
    assert ctx.lid_lifted is None and ctx.lid_at is None  # out of the fingers, on the box: no lid lies at the spot
    out = capsys.readouterr().out
    assert (
        "SET-DOWN: no table felt — " in out and "the lid is not let go: back up with it, and back onto the box" in out
    )
    assert "(no other spot is tried: a set-down that could not be watched says nothing of this spot" in out
    assert "SET-DOWN CONTACT" not in out and "DONE" not in out and "RELEASE as the retreat starts" not in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")


class _WalksBack(_Chain):
    """A chain that refuses the next `refuse_next` straight lines (the hand does not hold their attitude
    from where it stands) and, once `walk_ok`, walks to a pose turning as it goes."""

    refuse_next, walk_ok = 0, False

    def __init__(self):
        super().__init__()
        self.walked = []

    def straight_line(self, q0, xyz, quat, max_step_rad=None):
        if self.refuse_next:
            self.refuse_next -= 1
            return None, "a joint would jump 0.4 rad over one step"
        return super().straight_line(q0, xyz, quat, max_step_rad)

    def walk(self, q0, xyz, quat, step_m=None, step_rad=None, max_step_rad=None):
        if not self.walk_ok:
            return super().walk(q0, xyz, quat, step_m, step_rad, max_step_rad)
        self.walked.append((list(quat), step_m, step_rad))
        return [list(q0), [v + 0.01 for v in q0]], None


def test_the_way_back_over_the_box_turns_the_hand_back_where_no_line_holds_the_grips_attitude(
    ctx, monkeypatch, tmp_path
):
    """The set-down's hand stands turned to its spot, or leaning: from there no straight line holds the
    attitude the knob was gripped at (put_lid_back's way back over the box was only ever flown from the
    clear's end, which has it). Refused so, the way back over the box is the arm's own walk, turning back
    as it goes, in the carry walk's steps; the lid still goes down onto the box and the arm home."""
    chain = _WalksBack()
    real = rlo.put_lid_back

    def back(ctx_, cfg_, runner_, why, **kw):
        chain.refuse_next, chain.walk_ok = 1, True
        return real(ctx_, cfg_, runner_, why, **kw)

    monkeypatch.setattr(rlo, "put_lid_back", back)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], chain=chain, setdown="failed"
    )
    assert code == 1 and "place:open" not in rec.events
    after = rec.events[rec.events.index("place:touch") + 1 :]
    assert after == ["lid:back-up", "lid:back-over", "lid:put-back", "lid:release", "lid:rise-off", "home"]
    ((quat, step_m, step_rad),) = chain.walked
    assert quat == pytest.approx(list(rec.legs["lid:lift"].target[2]))  # back to the attitude the knob was held at
    assert (step_m, step_rad) == (rlo.CARRY_WALK_STEP_M, rlo.CARRY_WALK_STEP_RAD)
    (put,) = (r for r in rows if r["leg"] == "lid_put_back")
    assert put["ok"] is True


class _Spatial(_Chain):
    """A chain whose tool stands at its joints' first three (fk), the hand as it is, and whose straight
    lines end at the joints that put it at their target."""

    def fk(self, q):
        return np.eye(3), np.array([float(q[0]), float(q[1]), float(q[2])])

    def straight_line(self, q0, xyz, quat, max_step_rad=None):
        self.lines.append((list(xyz), list(quat)))
        return [list(q0), [float(v) for v in xyz] + [float(v) for v in q0[3:]]], None


def _put_back(ctx, monkeypatch, here, search=None, chain=None, lift_m=0.06, canister=True):
    """put_lid_back from the joints `here` (the tool at their first three: _Spatial, or `chain`), the knob
    gripped at [0.60, -0.10, 0.30] and lifted `lift_m` straight up (0.36); nothing flown, every run arrives.
    `canister` False: lid_low_over_box itself, else a stand-in that records what it is asked and passes.
    Returns (exit code, the runner stand-in: its runs' leg names and notes, the chain, what was asked of the
    canister)."""
    from box_opening.runtime import approach

    chain = chain or _Spatial()
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    monkeypatch.setattr(dp, "line_refusal", lambda chain_, pts: None)
    monkeypatch.setattr(rp, "_go_home", lambda *a, **k: True)
    asked = []
    if canister:
        monkeypatch.setattr(
            rlo, "lid_low_over_box", lambda ctx_, pts, held, q_grip=None, **kw: asked.append((pts, held))
        )
    ctx.lid_lifted = rlo.LiftOff(
        [],
        q_grip=[0.6, -0.1, 0.30, 0, 0, 0, 0],
        q_top=[0.6, -0.1, 0.30 + lift_m, 0, 0, 0, 0],
        quat=[0, 0, 0, 1],
        lift_m=lift_m,
    )
    ctx.client.live = [float(v) for v in here]

    class Flies:
        def __init__(self):
            self.runs, self.notes = [], []

        def run(self, legs, execute, lookahead=None):
            self.runs.append([lg.name for lg in legs])
            return [SimpleNamespace(ok=True, leg_name=lg.name, outcome="arrived", detail=None) for lg in legs]

        def note(self, leg, **kw):
            self.notes.append((leg, kw))

        def finish(self):
            pass

    runner = Flies()
    code = rlo.put_lid_back(ctx, load_press_demo(PINK), runner, "no other spot is tried", search=search)
    return code, runner, chain, asked


def test_the_lid_goes_back_over_the_box_at_the_height_it_is_carried_at_and_down_from_there(ctx, monkeypatch):
    """put_lid_back from a spot far out on the table (carry_back, another_spot): the way back over the box keeps
    the height the arm stands at with the lid, then comes straight down through the lift's top to where the knob
    was held. It went straight to the lift's top, sinking from the carry's height toward the box over the table
    between (review of 2026-12-02). From under the lift's top (none on record) it goes no lower than that."""
    code, runner, chain, _canister = _put_back(ctx, monkeypatch, [0.20, 0.40, 0.45, 0, 0, 0, 0])
    assert code == 1 and runner.runs[0] == ["lid:back-over", "lid:put-back"]
    (over, _q1), (down, _q2) = chain.lines[:2]
    assert over == pytest.approx([0.6, -0.1, 0.45]) and down == pytest.approx([0.6, -0.1, 0.30])
    assert [n for n, kw in runner.notes if n == "lid_put_back" and kw["ok"]] == ["lid_put_back"]
    _code, _runner, chain, _canister = _put_back(ctx, monkeypatch, [0.20, 0.40, 0.33, 0, 0, 0, 0])
    assert chain.lines[0][0] == pytest.approx([0.6, -0.1, 0.36])


class _ShortReach(_Spatial):
    """_Spatial whose straight lines do not solve where `refuses(start, target)` says so (the tool's xyz at the
    line's start and its target): an arm at its reach over a far box."""

    def __init__(self, refuses):
        super().__init__()
        self.refuses = refuses

    def straight_line(self, q0, xyz, quat, max_step_rad=None):
        if self.refuses([float(v) for v in q0[:3]], [float(v) for v in xyz]):
            self.lines.append((list(xyz), list(quat)))
            return None, "IK did not converge"
        return super().straight_line(q0, xyz, quat, max_step_rad)


@pytest.mark.parametrize(
    "short",
    ["over the box at the carry's height", "down from the carry's height"],
)
def test_where_the_way_back_at_the_carrys_height_does_not_solve_the_lid_goes_back_by_the_lifts_top(
    ctx, monkeypatch, capsys, short
):
    """A far box: the hand goes straight up only 20-28 mm over it before the arm runs out of reach, and the carry's
    height stands 76-105 mm over its top. Where the way back over the box at the height the arm stands at, or the
    way down from there, does not solve, the lid goes back the way it came, by the lift's top, as before the review
    of 2026-12-02 — its way back over the box asked what every carry is all the same — not held over the table
    (review round 2 of 2026-12-02)."""
    if short == "over the box at the carry's height":
        chain = _ShortReach(lambda start, xyz: abs(xyz[2] - 0.45) < 1e-9 and abs(xyz[0] - 0.6) < 1e-9)
    else:
        chain = _ShortReach(lambda start, xyz: start[2] > 0.40 and xyz[2] < 0.35)
    asked = []
    search = SimpleNamespace(
        way=lambda held: SimpleNamespace(held=held, path=lambda pts: asked.append([list(p[:3]) for p in pts]))
    )
    code, runner, chain, _canister = _put_back(
        ctx, monkeypatch, [0.20, 0.40, 0.45, 0, 0, 0, 0], search=search, chain=chain
    )
    assert code == 1 and runner.runs[0] == ["lid:back-over", "lid:put-back"]  # flown: by the lift's top
    targets = [xyz for xyz, _q in chain.lines]
    if short == "over the box at the carry's height":
        assert targets[:3] == [[0.6, -0.1, 0.45], [0.6, -0.1, 0.36], [0.6, -0.1, 0.30]]
        assert asked[-1][-1] == pytest.approx([0.6, -0.1, 0.36])  # the back-over flown asked as a carry
    else:
        assert targets[:4] == [[0.6, -0.1, 0.45], [0.6, -0.1, 0.30], [0.6, -0.1, 0.36], [0.6, -0.1, 0.30]]
        assert [a[-1] for a in asked] == [pytest.approx([0.6, -0.1, 0.45]), pytest.approx([0.6, -0.1, 0.36])]
    notes = dict(runner.notes)
    assert notes["lid_put_back_low"]["refused"].endswith("IK did not converge") and notes["lid_put_back"]["ok"]
    out = capsys.readouterr().out
    assert "the way back over the box at the height the arm stands at does not solve (" in out
    assert "by the lift's top, the way the lid came" in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")


class _StraightDown(_ShortReach):
    """_ShortReach with the hand straight down (trp.STRAIGHT_DOWN), as lid_low_over_box's lid hangs from it."""

    def fk(self, q):
        return np.array(trp.STRAIGHT_DOWN, float), np.array([float(q[0]), float(q[1]), float(q[2])])


@pytest.mark.parametrize("clear_mm", [10, 15], ids=["the short lift", "the full lift"])
def test_the_way_back_by_the_lifts_top_is_off_the_canister_as_the_lid_came_up(ctx, monkeypatch, capsys, clear_mm):
    """The way back by the lift's top (a far box, where the way at the carry's height does not solve) ends where
    the lid came up to, over the open canister. lid_low_over_box itself, the hand straight down over the box: it
    hangs the lid LID_HANG_M (13 mm) lower than the model does, and asked of the lift's top by the top the lid came
    off it refused the way the lid came up after the short lift (LIFT_OFF_MIN_CLEAR_M, 10 mm: 3 mm under) and
    passed it by 2 mm after the full one (LIFT_OFF_CLEAR_M, 15 mm). The canister's floor on that way is taken no
    higher than the lid's lowest point at the lift's top: both fly, the lid back on the box (review round 3 of
    2026-12-02)."""
    from box_opening.models.container import ContainerPose as Pose
    from box_opening.tasks.press_contact import pads_z

    chain = _StraightDown(lambda start, xyz: abs(xyz[2] - 0.45) < 1e-9 and abs(xyz[0] - 0.6) < 1e-9)
    clear = {10: rlo.LIFT_OFF_MIN_CLEAR_M, 15: rlo.LIFT_OFF_CLEAR_M}[clear_mm]
    assert 1000 * clear == pytest.approx(clear_mm) and rlo.LID_HANG_M == pytest.approx(0.013)
    lift = rlo.lift_off_m(ctx.model, clear)
    # the box under the knob, its top (the cameras') 5 mm under the lid's top as the fingers took it
    top = pads_z(chain, [0.6, -0.1, 0.30, 0, 0, 0, 0]) + rlo.GRIP_BELOW_LID_M
    ctx.cpose = Pose(xyz=(0.6, -0.1, top - 0.005 - float(ctx.model.dims[2])), yaw=0.0)
    asked = []
    search = SimpleNamespace(way=lambda held: SimpleNamespace(held=held, path=lambda pts: asked.append(1)))
    code, runner, chain, _asked = _put_back(
        ctx, monkeypatch, [0.20, 0.40, 0.45, 0, 0, 0, 0], search=search, chain=chain, lift_m=lift, canister=False
    )
    # (asked here with the grip's joints: the put-back has taken the lid off ctx.lid_lifted, back on the box)
    q_grip, q_top = [0.6, -0.1, 0.30, 0, 0, 0, 0], [0.6, -0.1, 0.30 + lift, 0, 0, 0, 0]
    under = rlo.box_top_z(ctx, q_grip) - float(rlo._lid_along(ctx, [q_top], q_top)[1][0])
    assert 1000 * under == pytest.approx(13.0 - clear_mm, abs=0.1)  # the lift's top by the top it came off: 3, -2
    assert rlo.lid_low_over_box(ctx, [q_top, q_top], q_top, q_grip=q_grip) == (
        "the lid's lowest point would pass 3 mm under the top it came off, over the open canister"
        if clear_mm == 10
        else None
    )
    assert code == 1 and runner.runs[0] == ["lid:back-over", "lid:put-back"] and asked == [1]
    assert [xyz for xyz, _q in chain.lines][:3] == [
        [0.6, -0.1, 0.45],
        pytest.approx([0.6, -0.1, 0.30 + lift]),
        [0.6, -0.1, 0.30],
    ]
    assert capsys.readouterr().out.rstrip().endswith("the lid is back on the box, and the arm is home")


def test_the_way_back_over_the_box_is_asked_what_every_carry_is_and_refused_holds_the_lid(ctx, monkeypatch, capsys):
    """With the search the lid's spots came from, the way back over the box is asked what every carry is asked
    of its path: off the canister (lid_low_over_box) and, on the search's map, at carry height over the table and
    over nothing that stands there (SpotSearch.way: LaterWay.path), the lid as the search's carries hold it. Where
    that refuses it, nothing flies: the arm holds the lid where it stands, said. Without a search (no map: the
    STOPs from over the box), nothing more is asked, as before."""
    asked = []

    def way(held):
        return SimpleNamespace(
            held=held,
            path=lambda pts: asked.append((pts, held))
            or "the lid would pass 12 mm " "inside what it must keep from what stands near [0.40, 0.10]",
        )

    search = SimpleNamespace(way=way)
    code, runner, _chain, canister = _put_back(ctx, monkeypatch, [0.20, 0.40, 0.45, 0, 0, 0, 0], search=search)
    assert code == 1 and runner.runs == []  # nothing flown
    ((pts, held),) = asked
    assert canister == [(pts, held)] and held == ctx.lid_lifted.q_grip  # the same line, the lid as gripped
    assert pts[0][:3] == pytest.approx([0.2, 0.4, 0.45]) and pts[-1][:3] == pytest.approx([0.6, -0.1, 0.45])
    ((_n, note),) = runner.notes
    assert note["ok"] is False and note["refused"].startswith("lid:back-over: the lid would pass 12 mm inside")
    out = capsys.readouterr().out
    assert "and the lid's way back onto the box is no way for the lid (lid:back-over: the lid would pass" in out
    assert out.rstrip().endswith("— the arm holds the lid")
    asked.clear()
    code, runner, _chain, canister = _put_back(ctx, monkeypatch, [0.20, 0.40, 0.45, 0, 0, 0, 0])
    assert asked == [] and canister == [] and runner.runs[0] == ["lid:back-over", "lid:put-back"]


@pytest.mark.parametrize("how", ["a set-down nobody watched", "the next spot's choice failed"])
def test_a_put_back_from_a_spot_is_asked_on_the_map_the_spot_was_chosen_on(ctx, monkeypatch, tmp_path, capsys, how):
    """The put-backs reached from a spot on the table hand put_lid_back the search the spot came from: back onto
    the box from the touch's end (carry_back, the set-down not watched) and from over a spot left (another_spot,
    no next spot). Its map refusing the way back over the box, nothing more flies after the way back up."""
    monkeypatch.setattr(
        rlo.SpotSearch,
        "way",
        lambda self, held=None: SimpleNamespace(held=held, path=lambda pts: "the hand would pass into what stands"),
    )
    if how == "the next spot's choice failed":
        real = rlo.SpotSearch.pick

        def pick(self, runner, q, **kw):
            if self.left:
                raise ValueError("no reach")
            return real(self, runner, q, **kw)

        monkeypatch.setattr(rlo.SpotSearch, "pick", pick)
    setdown = "failed" if how == "a set-down nobody watched" else ["never", "met"]
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=setdown
    )
    assert code == 1 and rec.events[rec.events.index("place:touch") + 1 :] == ["lid:back-up"]
    (back,) = (r for r in rows if r["leg"] == "lid_put_back")
    assert back["ok"] is False and back["refused"] == "lid:back-over: the hand would pass into what stands"
    assert "is no way for the lid (lid:back-over: the hand would pass into what stands)" in capsys.readouterr().out


def test_a_lid_that_met_the_table_is_let_go_there_and_only_then_the_run_says_it_is_on_the_table(
    ctx, monkeypatch, tmp_path, capsys
):
    """The watch felt the lid meet the table where the plan has it: the fingers open as the retreat
    starts, and the run's DONE says the lid is on the table, let go where the arm felt it."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 0 and rec.events[-3:] == HOME and "lid:back-up" not in rec.events
    (sd,) = (r for r in rows if r["leg"] == "reach_setdown")
    assert sd["credible"] is True
    out = capsys.readouterr().out
    assert "SET-DOWN CONTACT: the lid met the table +12 mm from where the plan put it" in out
    assert "DONE — box open, lid on the table at [" in out and "let go where the arm felt it meet the table" in out


class _FeltNothing(_Felt):
    """A set-down's watch that armed where its slow stretch began and felt nothing to the touch's end."""

    armed_t = 0.4

    def __init__(self):
        super().__init__("never")


def test_a_touch_that_felt_nothing_to_its_end_lets_the_lid_go_there_and_every_line_says_so(
    ctx, monkeypatch, tmp_path, capsys
):
    """LET_GO_AT_TOUCH_END (owner 2026-12-02): a touch flown to its end with nothing felt lets the lid go there.
    The line before the set-down said the lid is let go "only where the arm feels it meet the table", and the
    DONE "let go where the arm felt it meet the table", of a lid let go where it felt none (review of
    2026-12-02, consider). Both say the touch's end; only a lid held up higher is kept."""
    assert rlo.LET_GO_AT_TOUCH_END is True
    code, rec, _chain, _rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], setdown=_FeltNothing()
    )
    assert code == 0 and rec.events[-3:] == HOME and "lid:back-up" not in rec.events
    out = capsys.readouterr().out
    assert "SET-DOWN LET GO at the touch's end" in out
    assert (
        "let go where the arm feels it meet the table (no more than 35 mm over the plan) or, felt nowhere, at the "
        "touch's end; held up higher, up again with it and on to another spot" in out
    )
    assert "DONE — box open, lid on the table at [" in out
    assert out.rstrip().endswith("let go at the touch's end, where the arm felt no table, arm home")
    assert "let go only where" not in out and "where the arm felt it meet the table" not in out
    # the flag off, the line says what the run then does
    monkeypatch.setattr(rlo, "LET_GO_AT_TOUCH_END", False)
    assert "let go only where the arm feels it meet the table" in rlo._touch_says(SimpleNamespace(over_m=0.008))


def test_a_set_down_that_felt_no_table_and_cannot_fly_back_up_holds_the_lid(ctx, monkeypatch, tmp_path, capsys):
    """No line back up solves from where the arm stands: the fingers do not open, the arm holds the lid
    where it is, and says so (a person clears it) — and the springs let go (rp.let_go), once, after the
    set-down's execution: its reference stands where the descent was stopped or at the touch's end, under
    where the lid is held up, and something that held it was pressed 12-16 mm into, some 20-25 N
    (SETDOWN_STALL_REF_M). Nothing let go, the spring went on pressing the lid into it (review of
    2026-12-02, C7)."""
    monkeypatch.setattr(rlo, "retreat_from_live", lambda ctx_, carry, world: (None, "IK did not converge"))
    for felt in ("never", "held", "failed"):  # on to another spot, or back onto the box: all begin with the way up
        code, rec, _chain, _rows = _full_flow(
            ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=felt
        )
        assert code == 1 and rec.events[-1] == "place:touch" and "place:open" not in rec.events
        assert ctx.client.lets_go == [len(ctx.client.executed)]  # once, after the set-down's execution
        assert "no way back up solves from where the arm stands (IK did not converge) — the arm holds the lid" in (
            capsys.readouterr().out
        )


@pytest.mark.parametrize("felt", ["never", "held", "failed"])
def test_a_way_back_up_from_a_set_down_that_felt_no_table_that_does_not_start_lets_the_springs_go(
    ctx, monkeypatch, tmp_path, capsys, felt
):
    """The way back up with the lid (the 7th goal, after the set-down's: the lift to it one goal since 2026-12-04)
    refused by the driver: nothing
    went out, and the set-down's reference still stands where it pressed the lid into what held it, or
    under the plan's table at the touch's end. The arm holds the lid, the springs let go once, exit 1:
    no put-back, no other spot (review of 2026-12-02, C7: it let go only of a way up stopped part way)."""
    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0)],
        extent=ROOMY,
        scene=_table(),
        setdown=felt,
        ends={7: trp.REJECTED},
    )
    assert code == 1 and len(ctx.client.executed) == 7 and ctx.client.lets_go == [7]
    assert rec.events[-1] == "lid:back-up" and "place:open" not in rec.events
    assert not [r for r in rows if r["leg"] == "lid_put_back"]
    assert "and the way back up with the lid did not start (goal rejected by the driver) — the arm holds the lid" in (
        capsys.readouterr().out
    )


def test_the_set_down_watch_starts_above_where_the_plan_has_the_lid_meet_the_table(monkeypatch):
    """watch_setdown: the plan has the lid meet the table SETDOWN_PAST_M
    over the touch's end (carry.over_m: the touch goes on that far under it,
    for the arm to feel a table that stands where the plan has it); the
    watch begins SETDOWN_WATCH_M above the plan's table — where the slow
    stretch begins — on the execution's last stretch below there (final),
    from its first motion leg (not a gripper leg before it), cuts where the
    lid meets (past 0), and stops the descent where it fails: it is told
    the joints the way down ends at, where the slow stretch begins."""
    from box_opening.runtime import approach
    from box_opening.runtime.legs import Kind
    from box_opening.tasks.press_contact import pads_z

    class Chain:
        def fk(self, q):
            return np.eye(3), np.array([0.0, 0.0, float(q[0])])

    monkeypatch.setattr(approach, "_chain", lambda: Chain())
    close = SimpleNamespace(kind=Kind.GRIPPER, stop_when=None)
    lift = SimpleNamespace(kind=Kind.MOTION, stop_when=None)
    touch = SimpleNamespace(kind=Kind.MOTION, stop_when=None, goal_joints=[0.25] + [0.0] * 6)
    down = SimpleNamespace(kind=Kind.MOTION, stop_when=None, goal_joints=[0.338] + [0.0] * 6)
    carry = SimpleNamespace(legs=[SimpleNamespace(), down, touch], over_m=rlo.SETDOWN_PAST_M, contact=None)
    ctx = SimpleNamespace(client=SimpleNamespace())
    got = rlo.watch_setdown(ctx, [close, lift, down, touch], carry)
    end = pads_z(Chain(), touch.goal_joints)
    assert lift.stop_when is got is carry.contact and close.stop_when is None
    assert isinstance(got, rlo.SetdownContact) and got.abort_on_failure is True
    assert got.end_z == pytest.approx(end) and got.top_z == pytest.approx(end + rlo.SETDOWN_PAST_M)
    assert got.arm_z == pytest.approx(end + rlo.SETDOWN_PAST_M + rlo.SETDOWN_WATCH_M) and got.past_m == 0.0
    assert got.cut is True and got.final is True and rlo.SETDOWN_WATCH_M == rlo.SETDOWN_SLOW_M
    assert (got.settle_s, got.credible_m, got.held_m) == (0.6, 0.035, 0.015)
    assert got.slow_q == down.goal_joints and down.stop_when is None
    assert not got.credible() and got.refusal()[0] == "never"  # nothing fed: nothing says the lid met the table


def test_a_set_down_that_would_not_fly_in_the_execution_its_watch_rides_does_not_fly(
    ctx, monkeypatch, tmp_path, capsys
):
    """The set-down's watch rides the first motion leg of the execution it is put on: the lift's, where it
    flies on from the close to the set-down as one, else the carry's. Every carry here is made to fly
    its touch as an execution of its own (another chain): the clear and the carry planned ahead are not flown
    as one, the lift and the clear fly alone; the carry after it does not fly, and the lid goes back on the
    box. No set-down flies unwatched."""
    real = rlo.plan_carry

    def split(*a, **k):
        carry, why = real(*a, **k)
        if carry is not None:
            carry.legs[-1].chain = carry.legs[-2].chain + 1
        return carry, why

    monkeypatch.setattr(rlo, "plan_carry", split)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY)
    assert code == 1 and "place:touch" not in rec.events and "place:open" not in rec.events
    after = rec.events[rec.events.index("grip:close") :]
    assert after[:4] == [*CLOSE, "spot-stop"]  # the lift and the clear alone, then the spot look
    assert after[4:8] == ["lid:back-over", "lid:put-back", "lid:release", "lid:rise-off"] and after[-1] == "home"
    out = capsys.readouterr().out
    assert "the lift and the carry planned ahead would not fly as one execution" in out
    assert "PUT BACK: the lid's way to the table would not fly as one execution" in out


def test_every_press_is_stopped_at_its_touchs_force_and_watched_all_the_way_down(ctx, monkeypatch, tmp_path):
    """Contact detection rides each press's way in (its lead's stop_when). Every press's stroke, a press
    once more (the knob not up after the first) too, is stopped by the force on the button (dp.PRESS_BY_FORCE:
    the touch, owner 2026-12-03), not where the pads meet it (its cut off, past it by nothing); each watches
    its whole descent
    (final, from where its stroke begins), refuses a contact off the band, and stops on a watch
    that fails."""
    from box_opening.tasks import press_contact as pc

    real, watched = dp.watch_press, []

    def watch(ctx_, legs, stroke, top_z, cut=True):
        got = real(ctx_, legs, stroke, top_z, cut=cut)
        watched.append((legs[0].name, legs[0].stop_when is got, got))
        return got

    monkeypatch.setattr(dp, "watch_press", watch)
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, NOT_UP_TWICE)
    assert code == 1
    assert [(lead, on, got.cut) for lead, on, got in watched] == [("reach:re-aim", True, False)] * 2
    assert [got.past_m for _lead, _on, got in watched] == [0.0, 0.0]
    assert all(isinstance(got.ceiling, dp.StrokeForce) for _lead, _on, got in watched)
    for _lead, _on, got in watched:
        assert isinstance(got, pc.PressContact) and got.final and got.abort_on_failure
        # the band, both ends up by what flatbot's fingers reach past the pads it measures (constants, 2026-11-17)
        assert got.early_m == pytest.approx(pc.CONTACT_EARLY_M + FINGERS_PAST_MODEL_M)
        assert got.late_m == pytest.approx(pc.CONTACT_LATE_M - FINGERS_PAST_MODEL_M)
        assert got.slow_z == pytest.approx(got.top_z + dp.TOUCH_SLOW_M) and got.arm_z >= got.slow_z


@pytest.mark.parametrize("press_only", [False, True], ids=["the full run", "the press alone"])
def test_a_touch_not_held_ends_the_run_where_the_arm_holds(ctx, monkeypatch, tmp_path, capsys, press_only):
    """A touch the driver did not take the hold at lets go (dp.compliant_hold), and the hold comes back
    not free, "... — the arm holds". The full run's press (_press_and_back) and the
    press-only run (reach_press._fly_way_in) end there as for a way in that stopped part-way: a STOP that
    says it, exit code 1, and nothing flown after the hold — no rise, no grip, no second press."""
    monkeypatch.setattr(rp.time, "sleep", lambda s: None)
    why = "the driver did not take the hold where the touch stopped the stroke; the springs let go — the arm holds"

    def stopped(*_a):
        return dp.DepthPress(free=False, why=why, judged=False)

    aims = [(BUTTON, 0.4)] if press_only else NOT_UP_TWICE
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, aims, press_only=press_only, before_hold=stopped)
    assert code == 1
    assert rec.events.count("hold") == 1 and rec.events[-1] == "hold"
    assert "[press_demo] STOP: %s" % why in capsys.readouterr().out


def test_the_drivers_force_is_logged_at_the_press_and_the_set_down(ctx, monkeypatch, tmp_path):
    """Owner 2026-11-04: log the driver's estimate of the force on the tool (/ee_state) beside the
    run's own (the springs' pull at the hold; the set-down's), never instead of it."""
    asked = []

    def ee_force(since=None, span_s=None):
        asked.append((since, span_s))
        return {"mean_n": [0.4, -0.3, 18.2], "peak_up_n": 21.0, "peak_n": 21.1, "samples": 15}

    monkeypatch.setattr(ctx.client, "ee_force", ee_force, raising=False)
    code, _rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 0
    (sd,) = (r for r in rows if r["leg"] == "reach_setdown")  # the hold's: test_depth_press
    assert sd["driver_force"]["at_release"]["mean_n"] == [0.4, -0.3, 18.2]
    assert (None, 0.2) in asked


@pytest.mark.parametrize("verdict", ["early", "late", "never", "failed"])
def test_a_press_refused_by_its_contact_goes_back_up_and_home(ctx, monkeypatch, tmp_path, capsys, verdict):
    """Review round 2: a contact well off the cameras' top, none at all, or a watch that failed:
    the press is not pressed on, the springs let go where the stroke stopped, the arm goes back
    to the look pose and home, and the run STOPs with why (the node's contact_* codes)."""
    real = dp.watch_press
    why = {
        "early": "the press met something 60 mm above the button's top as the cameras saw it (more than 45): "
        "something else is in the way — the press was stopped there; nothing was pressed",
        "late": "the pads met nothing down to 28 mm below the button's top as the cameras saw it (more than 25): "
        "the box is not where it was seen — the press was stopped there",
        "never": "the press stroke ended with the pads meeting nothing: the box is not where it was seen",
        "failed": "the press's contact watch failed (ValueError: x) — the press was stopped there",
    }[verdict]

    def watch(ctx_, legs, stroke, top_z, cut=True):
        got = real(ctx_, legs, stroke, top_z, cut=cut)
        got.refusal = lambda: (verdict, why)
        return got

    monkeypatch.setattr(dp, "watch_press", watch)
    let_go = []
    monkeypatch.setattr(rp, "let_go", lambda ctx_: let_go.append(1))
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 1 and rec.events[-1] == "home"
    assert "reach:slide-out" in rec.events and not any(e.startswith("grip:") for e in rec.events)
    (refused,) = (r for r in rows if r["leg"] == "press_refused")
    assert refused["verdict"] == verdict and refused["why"] == why
    assert not any(r["leg"] == "depth_compliant_press" for r in rows)  # no hold: nothing pressed on
    assert let_go and ("STOP: " + why) in capsys.readouterr().out


@pytest.mark.parametrize("push, flown", [(0.03, True), (0.05, False)])
def test_the_home_planned_on_the_way_back_flies_only_from_where_it_starts(
    ctx, monkeypatch, tmp_path, capsys, push, flown
):
    """The arm pushed `push` rad on joint_2 off the look pose while it
    looked: within DRIFT_REPLAN_RAD the home planned while the way back
    flew is flown, as the runner flies any planned leg from there; beyond,
    home is planned from where the arm stands — a plan from somewhere else
    is never flown."""
    real = rlo.knob_look

    def pushed(node, ctx_, *rest):
        ctx_.client.live[1] += push
        return real(node, ctx_, *rest)

    monkeypatch.setattr(rlo, "knob_look", pushed)
    plans = _home_plans(monkeypatch)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (MOVED, 9.0)])
    assert code == 1 and rec.events[-3:] == ["aim:reach-after", "aim:reach-confirm", "home"]
    (ahead,) = (r for r in rows if r["leg"] == "home_ahead")
    assert ahead["flown"] is flown and ahead["off_rad"] == pytest.approx(push)
    look = plans[0][0]  # where the way back ended
    here = [v + (push if j == 1 else 0.0) for j, v in enumerate(look)]
    if flown:
        assert len(plans) == 1 and rec.legs["home"] is plans[0][1][-1]
    else:
        assert [at for at, _legs in plans] == [look, None] and rec.legs["home"] is plans[1][1][-1]
        assert rec.legs["home"].traj.points[0].positions == pytest.approx(here)
        assert "home is planned again from here" in capsys.readouterr().out


@pytest.mark.parametrize(
    "aims, knuckle, ends, refuse, at_rest",
    [
        ([(BUTTON, 0.4), (UP, 9.0)], AIR, None, (), False),
        ([(BUTTON, 0.4), (UP, 9.0)], AIR, None, (2, 3), True),  # two back-outs (the second grip, 1 cm lower)
        ([(BUTTON, 0.4), (UP, 9.0)], KNOB_ON, {4: trp.REJECTED}, (), True),
        (NOT_UP_TWICE, KNOB_ON, None, (2,), True),
        (NOT_UP_TWICE[:3], KNOB_ON, {4: trp.REJECTED}, (), True),
    ],
    ids=[
        "backed out",
        "backed out, its home refused",
        "the grip's way down did not start",
        "pressed once more, its home refused",
        "the way in once more did not start",
    ],
)
def test_the_home_planned_on_the_way_back_is_dropped_once_the_arm_moves_on(
    ctx, monkeypatch, tmp_path, aims, knuckle, ends, refuse, at_rest
):
    """The grip's way down to the knob, or a press once more, sends the arm
    off the look pose; it comes back within DRIFT_REPLAN_RAD of where the
    home planned on the way back starts (the fake re-aim is 0.01 rad; a
    way down, or in, that did not start, 0). That home is never flown
    after: the stop flies the one planned while the arm came back (the
    back-out's), else one planned where the arm stands, the run log saying
    none was in hand."""
    from box_opening.constants import DRIFT_REPLAN_RAD

    plans = _home_plans(monkeypatch, refuse)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, knuckle=knuckle, ends=ends, one_motion=False)
    assert code == 1 and rec.events[-1] == "home"
    first = plans[0]  # the way back's
    home = rec.legs["home"]
    assert max(abs(a - b) for a, b in zip(home.traj.points[0].positions, first[0], strict=False)) <= DRIFT_REPLAN_RAD
    assert home is not first[1][-1] and home is plans[-1][1][-1]
    assert (plans[-1][0] is None) is at_rest  # at rest: from where the arm stands
    (ahead,) = (r for r in rows if r["leg"] == "home_ahead")
    assert ahead["flown"] is not at_rest and (ahead["off_rad"] is None) is at_rest  # none in hand: off_rad None


# ---- the lid's spot, chosen with the lid lifted: never a refusal ---------------

BOX_XY = BUTTON[:2]
SMALL = (BOX_XY[0] - 0.22, BOX_XY[0] + 0.22, BOX_XY[1] - 0.22, BOX_XY[1] + 0.22)  # no spot beside the box fits
ROOMY = (BOX_XY[0] - 0.6, BOX_XY[0] + 0.6, BOX_XY[1] - 0.6, BOX_XY[1] + 0.6)
TABLE_Z = BUTTON[2] - 0.121


def _table(xy=BOX_XY, r=0.6, step=0.01, z=TABLE_Z):
    """A flat table's points round `xy`, and the box standing on it."""
    g = np.arange(-r, r + 1e-9, step)
    X, Y = np.meshgrid(g + xy[0], g + xy[1], indexing="ij")
    flat = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], -1)
    box = flat[np.hypot(flat[:, 0] - xy[0], flat[:, 1] - xy[1]) < 0.0525].copy()
    flat = flat[np.hypot(flat[:, 0] - xy[0], flat[:, 1] - xy[1]) >= 0.0525]
    box[:, 2] = z + 0.121
    return np.concatenate([flat, box])


def _wall(pts, inner=0.15, outer=0.45, tall=0.30):
    """`pts` with everything from `inner` to `outer` round the box standing
    `tall`: no room for the lid anywhere the hand reaches."""
    pts = pts.copy()
    d = np.hypot(pts[:, 0] - BOX_XY[0], pts[:, 1] - BOX_XY[1])
    pts[(d > inner) & (d < outer), 2] = TABLE_Z + tall
    return pts


def test_a_small_table_no_longer_stops_the_run_before_anything_moves(ctx, monkeypatch, tmp_path, capsys):
    """2026-10-28: five full runs stopped "nowhere to set the lid down"
    before any motion. Nothing is resolved at the start now: the lid comes
    off, and with no spot beside the box in the set-down zone and no camera
    data, it goes to the nearest table point the hand reaches, off the box —
    placed, exit 0, and said once, as information. As before 2026-12-04 (LIBERAL_SPOTS and
    clear_table.UNSEEN_REFUSES off): with them on, this small table's map has a 'clear' spot behind the box."""
    from box_opening.perception import clear_table

    monkeypatch.setattr(clear_table, "UNSEEN_REFUSES", True)
    monkeypatch.setattr(rlo, "LIBERAL_SPOTS", False)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=SMALL)
    assert code == 0 and rec.events[:2] == ["reach:look", "aim:reach-aim"] and rec.events[-3:] == HOME
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["tier"] == "nearest"
    out = capsys.readouterr().out
    assert "nowhere to set the lid down" not in out and "STOP" not in out
    assert "the nearest table point the hand reaches, off the box" in out
    x0, x1, y0, y1 = SMALL
    assert x0 < ctx.lid_drop.xyz[0] < x1 and y0 < ctx.lid_drop.xyz[1] < y1  # on the table
    assert math.hypot(ctx.lid_drop.xyz[0] - BOX_XY[0], ctx.lid_drop.xyz[1] - BOX_XY[1]) > 0.105  # off the box


def test_the_nearest_spot_keeps_the_lid_off_the_box_s_holder(ctx, monkeypatch, tmp_path, capsys):
    """Sweep lid_spot-g-3: 2026-10-30 13:35 set the lid down 0.120 m from
    the box, on the blue holder's flange, and the holder tipped. The
    'nearest' rings now start with the lid's rim NEAREST_CLEAR_M off the
    box, centred on the box where the press held its button. As before 2026-12-04 (LIBERAL_SPOTS and
    clear_table.UNSEEN_REFUSES off): with them on, this small table's map has a 'clear' spot behind the box,
    over what the camera did not see, and the 'nearest' tier is not reached."""
    from box_opening.perception import clear_table
    from box_opening.tasks.press_demo import container_half

    monkeypatch.setattr(clear_table, "UNSEEN_REFUSES", True)
    monkeypatch.setattr(rlo, "LIBERAL_SPOTS", False)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=SMALL)
    assert code == 0
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    lid_r = 0.5 * max(ctx.model.lid_dims[:2])
    first = container_half(ctx.model) + lid_r + rlo.NEAREST_CLEAR_M
    assert spot["tier"] == "nearest" and first == pytest.approx(0.155, abs=0.005)
    cx, cy = rlo.nearest_centre(ctx)
    assert math.hypot(ctx.lid_drop.xyz[0] - cx, ctx.lid_drop.xyz[1] - cy) >= first - 1e-6
    assert ctx.held_xy == pytest.approx(BUTTON[:2])  # the fake hold held the pads on the button


def test_no_spot_of_any_tier_lands_the_lid_inside_the_no_land_radius(ctx, monkeypatch):
    """Owner 2026-11-04: "in run 2 the lid accidentally landed on the rim. we need to make a no
    land radius around the box" — 12:40's lid set down 114 mm from where the press held the
    button. Whatever tier offers a spot (here the clear tier's first, 0.12 m off, as 12:40's
    ring was), one whose disc comes within NO_LAND_CLEAR_M of the box's footprint round where the
    press held its button, or where ctx.cpose has the box, is passed over and never counted as
    a try; the first spot outside both is taken, and the run record says how far outside."""
    from box_opening.models.container import from_container
    from box_opening.runtime import approach
    from box_opening.tasks.press_demo import container_half

    r = rlo.no_land_radius(ctx.model)
    assert r == pytest.approx(container_half(ctx.model) + 0.5 * max(ctx.model.lid_dims[:2]) + rlo.NO_LAND_CLEAR_M)
    # the pink canister: 20 mm rim to rim (owner 2026-12-04, "very liberal": it was 50)
    assert rlo.no_land_radius(ContainerModel.load(PINK)) == pytest.approx(0.125)
    bx, by = float(ctx.cpose.xyz[0]), float(ctx.cpose.xyz[1])
    button = from_container(ctx.cpose, ctx.model.button_offset)
    ctx.held_xy = (float(button[0]), float(button[1]) - 0.040)  # the aim 40 mm off where the press held it
    cx, cy = rlo.box_centres(ctx)[1]
    assert (cx, cy) == pytest.approx((bx, by - 0.040))
    rim = ContainerPose(xyz=(cx, cy - 0.114, -0.07), yaw=0.0)  # 12:40's: 114 mm from the held button
    aimed = ContainerPose(xyz=(bx, by + 0.110, -0.07), yaw=0.0)  # 110 mm from the aim, 150 from the held one
    clear = ContainerPose(xyz=(bx, by + 0.200, -0.07), yaw=0.0)  # outside both
    assert rlo.box_clearance(ctx, rim) < 0 and rlo.box_clearance(ctx, aimed) < 0 < rlo.box_clearance(ctx, clear)
    from box_opening.perception.clear_table import Spot

    def three(m, cpose, worlds, tmap_, table_z, judged_out=None, hand_at=None, cache=None):
        judged_out.extend(Spot(d.xyz[:2], 0.0, 0.02, "nothing", 0.0) for d in (rim, aimed, clear))
        return [], None

    monkeypatch.setattr(rlo, "lid_spots", three)
    monkeypatch.setattr(rlo, "TIER_TRIES", dict(rlo.TIER_TRIES, clear=1))  # one try: the passed-over are not tries
    checked = []
    tmap = _standing_ring((bx, by), 0.5, 0.6)  # seen, nothing standing near the box

    def reach(ctx_, d, q, seeds=()):
        checked.append(d)
        return None

    drop, tier, _says = next(rlo.spot_candidates(ctx, tmap, -0.07, [0.0] * 7, reach=reach))
    assert (drop, tier) == (rlo.toward_bowl(ctx, clear), "clear") and checked == [drop]  # the camera toward the box
    note = rlo.no_land_note(ctx, drop)
    assert note["radius_mm"] == pytest.approx(1000 * r, abs=0.1) and note["clear_mm"] > 0 and len(note["centres"]) == 2
    # and where no room was judged (the tiers of 12:40's run: beside the box, nearest): every spot offered
    # lies outside the radius
    monkeypatch.setattr(rlo, "lid_spots", lambda *a, **k: ([], "none judged"))
    monkeypatch.setattr(approach, "_chain", lambda: _Chain())
    offered = list(rlo.spot_candidates(ctx, tmap, -0.07, [0.0] * 7, reach=lambda *a, **k: None))
    assert offered and all(rlo.box_clearance(ctx, d) >= 0.0 for d, _t, _s in offered)


def _standing_ring(centre, inner, outer, cell=0.02, tall=0.03):
    """A TableMap with something `tall` standing from `inner` to `outer`
    round `centre` (a holder's flange), the rest seen bare."""
    from box_opening.perception.clear_table import TableMap

    n = 60
    x0, y0 = centre[0] - n * cell / 2, centre[1] - n * cell / 2
    xs = x0 + (np.arange(n) + 0.5) * cell
    ys = y0 + (np.arange(n) + 0.5) * cell
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    d = np.hypot(X - centre[0], Y - centre[1])
    tall_ = np.where((d >= inner) & (d <= outer), tall, np.nan)
    return TableMap(x0, y0, cell, tall_, np.ones((n, n), bool), np.zeros((n, n), bool), tuple(centre))


def _bare(monkeypatch, ctx):
    """A table seen bare all round ctx's box (a TableMap), no room judged on it (lid_spots finds
    none): the tiers that follow the room's — beside the box, the nearest — on a measured table."""
    monkeypatch.setattr(rlo, "lid_spots", lambda *a, **k: ([], "none judged"))
    return _standing_ring((float(ctx.cpose.xyz[0]), float(ctx.cpose.xyz[1])), 5.0, 6.0)


def test_the_nearest_rings_centre_on_the_held_button_and_pass_over_what_stands(ctx):
    from box_opening.models.container import from_container

    button = from_container(ctx.cpose, ctx.model.button_offset)
    bx, by = float(ctx.cpose.xyz[0]), float(ctx.cpose.xyz[1])
    assert rlo.nearest_centre(ctx) == (bx, by)  # no press held: the box as aimed
    ctx.held_xy = (float(button[0]) + 0.007, float(button[1]) - 0.017)  # 13:35's press, 18 mm off the aim
    assert rlo.nearest_centre(ctx) == pytest.approx((bx + 0.007, by - 0.017))
    ctx.held_xy = (float(button[0]) + 0.05, float(button[1]))  # not this box where it is now
    assert rlo.nearest_centre(ctx) == (bx, by)
    ctx.held_xy = (float(button[0]) + 0.007, float(button[1]) - 0.017)
    cx, cy = rlo.nearest_centre(ctx)
    pts = rlo._nearest_points(ctx, -0.07)
    r0 = min(math.hypot(p.xyz[0] - cx, p.xyz[1] - cy) for p in pts)
    lid_r = 0.5 * max(ctx.model.lid_dims[:2])
    # a flange standing out to 0.12 m: no spot whose disc (and LID_CLEAR_M) covers it
    flange = _standing_ring((cx, cy), 0.06, 0.12)
    kept = rlo._nearest_points(ctx, -0.07, flange)
    near = min(math.hypot(p.xyz[0] - cx, p.xyz[1] - cy) for p in kept)
    assert near > r0 and near - lid_r - rlo.clear_table.LID_CLEAR_M > 0.12 - 0.02  # past the flange's cells
    assert len(kept) < len(pts)


def _aim_frame(ctx, table_off=-0.02, h=0.5):
    """watcher.last_aim_frame as press_demo keeps it: a wrist frame looking
    straight down from `h` over the box onto a bare table `table_off` below
    the scene camera's (the box's base), and that offset as the aim read it."""
    from types import SimpleNamespace

    bx, by, bz = (float(v) for v in ctx.cpose.xyz)
    k = np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]])
    depth = np.full((240, 320), h + bz - (bz + table_off), np.float32)
    rot, trans = np.diag([1.0, -1.0, -1.0]), np.array([bx, by, bz + h])
    snap = SimpleNamespace(depth=depth, k=k, color=None, color_stamp=None)
    return "reach-aim", (snap, (rot, trans), {}), table_off


def test_the_look_poses_wrist_frame_is_a_cloud_on_its_own_table_moved_as_the_box_was(ctx):
    """Sweep lid_spot-pool-aim-frame, as the safety verifier corrected it:
    the wrist's cloud on its own table plane (it sits 7-68 mm below the
    scene camera's) and moved AIM_FORWARD_M as the box was from the aim; the
    fingers and the box taken out."""
    from types import SimpleNamespace

    from box_opening.perception import clear_table
    from box_opening.tasks.press_demo import container_half

    watcher = SimpleNamespace(last_aim_frame=_aim_frame(ctx))
    table_z = float(ctx.cpose.xyz[2])
    (pts, tz), why = rlo.aim_cloud(ctx, watcher, table_z)
    assert why is None and tz == pytest.approx(table_z - 0.02)
    assert pts[:, 2] == pytest.approx(table_z - 0.02, abs=1e-6)  # the table the wrist sees, where it reads it
    bx, by = float(ctx.cpose.xyz[0]), float(ctx.cpose.xyz[1])
    _tag, (snap, (rot, trans), _x), _off = watcher.last_aim_frame
    raw = clear_table.depth_points(snap.depth, snap.k, rot, trans)
    raw = raw[np.hypot(raw[:, 0] - bx, raw[:, 1] - by) > container_half(ctx.model) + clear_table.BOX_CLEAR_M]
    d = math.hypot(bx, by)
    shift = np.array([rp.AIM_FORWARD_M * bx / d, rp.AIM_FORWARD_M * by / d])
    assert len(pts) == len(raw) and pts[:, :2] == pytest.approx(raw[:, :2] + shift)
    for kept, why_none in (
        (None, "no aim kept its frame"),
        (("reach-aim", None, -0.02), "the aim's frame had no pose"),
        ((*_aim_frame(ctx)[:2], float("nan")), "the wrist read no table of its own at the aim"),
    ):
        assert rlo.aim_cloud(ctx, SimpleNamespace(last_aim_frame=kept), table_z) == (None, why_none)


def test_the_retreat_from_the_lid_flies_from_where_the_arm_stands_held_at_its_start(ctx, monkeypatch):
    """Sweep planning-retreat-from-live, as verified: the planned retreat
    starts where the touch was sent, and the arm stands 8-43 mrad off that
    at the release — the 40 mrad drift gate refused two of seven. It is
    solved from the joints read, on the planned line's branch, and holds
    RETREAT_HOLD_S at its start; the home planned ahead flies from its end
    only within the drift gate."""
    from types import SimpleNamespace

    from box_opening.constants import DRIFT_REPLAN_RAD
    from box_opening.runtime import approach

    chain = _Chain()
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    planned = [[0.1] * 7, [0.11] * 7]
    carry = SimpleNamespace(retreat=planned, quat=[0.0, 1.0, 0.0, 0.0])
    world = ("full", "full.yaml")
    live = [0.1] * 7
    live[3] += 0.0428  # 14:26's 42.8 mrad
    ctx.client.joints = lambda: list(live)
    lg, off = rlo.retreat_from_live(ctx, carry, world)
    assert lg.name == "place:retreat" and lg.start_hold_s == rlo.RETREAT_HOLD_S == 0.15  # (0.25 until 2026-12-04)
    assert list(lg.traj.points[0].positions) == pytest.approx(live)  # from where the arm stands
    assert off == pytest.approx(0.0428) and off > DRIFT_REPLAN_RAD  # the fake line ends as far off as it starts
    live[2] = 0.1 + 2 * math.pi  # joint_3, continuous, read a turn round: put on the planned line's branch
    lg, off = rlo.retreat_from_live(ctx, carry, world)
    assert lg.traj.points[0].positions[2] == pytest.approx(0.1) and off == pytest.approx(0.0428)
    stuck = SimpleNamespace(fk=chain.fk, straight_line=lambda q0, xyz, quat: (None, "IK did not converge"))
    monkeypatch.setattr(approach, "_chain", lambda: stuck)
    assert rlo.retreat_from_live(ctx, carry, world) == (None, "IK did not converge")


def test_a_retreat_from_where_the_arm_stands_that_ends_past_the_drift_gate_plans_home_after_it(
    ctx, monkeypatch, tmp_path
):
    """The home planned ahead starts where the planned retreat ends: one
    from the live joints ending past DRIFT_REPLAN_RAD of that is not flown
    (the runner would refuse it with the lid let go), home is planned from
    where the retreat ends, while it flies."""
    real = rlo.retreat_from_live
    monkeypatch.setattr(rlo, "retreat_from_live", lambda c, carry, world: (real(c, carry, world)[0], 0.05))
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 0
    (back,) = (r for r in rows if r["leg"] == "retreat_from_live")
    assert (back["home_ahead"], back["home_flies"]) == (True, False)
    homes = [at for name, at in rec.plans if name == "home"]
    assert homes[-1] == rec.events.index("place:retreat") + 1  # planned as the retreat flew, from where it ends
    assert rec.events[-3:] == HOME


def test_a_home_planned_ahead_flies_after_the_release_only_from_where_the_arm_stands_at_its_start(
    ctx, monkeypatch, tmp_path, capsys
):
    """The retreat from where the arm stood is said to end 0.02 rad from the one home was planned from,
    within the gate; the arm then stands 0.05 rad off where it ends (a lag, a push), past the gate from
    where the home planned ahead starts. That home is not flown (the runner would re-plan it with none
    of home's own checks): home is planned at rest from where the arm stands, and flies from there."""
    from box_opening.constants import DRIFT_REPLAN_RAD

    real = rlo.retreat_from_live
    after_retreat = []

    def retreat(c, carry, world):
        after_retreat.append(True)
        return real(c, carry, world)[0], 0.02

    monkeypatch.setattr(rlo, "retreat_from_live", retreat)
    real_execute = ctx.client.execute

    def execute(traj_, *a, **k):
        out = real_execute(traj_, *a, **k)
        if after_retreat == [True]:  # the release and the retreat's execution: the arm ends 0.05 rad off
            after_retreat.append(False)
            ctx.client.live[3] += 0.05
        return out

    monkeypatch.setattr(ctx.client, "execute", execute)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 0 and rec.events[-3:] == HOME
    (back,) = (r for r in rows if r["leg"] == "retreat_from_live")
    assert (back["home_ahead"], back["home_flies"]) == (True, True)  # within the gate as the ends are compared
    (after,) = (r for r in rows if r["leg"] == "retreat_from_live_after")  # ... and what happened
    assert after["home_flies"] is False and rows.index(after) > rows.index(back)
    (ahead,) = (r for r in rows if r["leg"] == "home_ahead")
    assert ahead["flown"] is False and ahead["off_rad"] > DRIFT_REPLAN_RAD
    homes = [at for name, at in rec.plans if name == "home"]
    assert homes[-1] == rec.events.index("home")  # planned once more, at rest, after the retreat
    start = rec.legs["home"].traj.points[0].positions
    assert ctx.client.exec_starts[-1] == pytest.approx(start)  # from where the arm stood
    assert start[3] == pytest.approx(rec.legs["place:retreat"].goal_joints[3] + 0.05)
    assert "home is planned again from here" in capsys.readouterr().out


def test_fingers_that_do_not_open_at_the_table_when_the_open_goes_out_blocking_stop_the_run_with_the_arm_let_go(
    ctx, monkeypatch, tmp_path, capsys
):
    """The open at the table cannot be sent under the retreat (no knuckle heard), so it goes out blocking
    and fails: the same stop as an open that fails once joined. The arm lets go, exit 1: no retreat, no
    home, and the run does not say DONE with the lid in the fingers."""
    real = rlo.retreat_from_live

    def at_release(c, carry, world):
        held = c.client.gripper_cmd
        c.client.gripper_send = lambda position: None
        c.client.gripper_cmd = lambda position: held(position) if position is None else (False, AIR, False)
        return real(c, carry, world)

    monkeypatch.setattr(rlo, "retreat_from_live", at_release)
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    out = capsys.readouterr().out
    assert code == 1
    assert rec.runs[-1][0] == RELEASED and rec.runs[-1][1] == []  # the release's run sent no motion
    assert "home" not in rec.events[rec.events.index("place:open") :]
    assert ctx.client.lets_go == [len(ctx.client.executed)]  # let go once, after the last execution
    assert "STOP: the fingers did not open at the table" in out and "DONE" not in out


def test_a_retreat_the_run_refuses_at_the_table_is_not_taken_for_fingers_that_did_not_open(
    ctx, monkeypatch, tmp_path, capsys
):
    """Only the open's own failure is fingers that did not open: a retreat from the lid the run refuses
    before anything goes out is flown as it was before, its line from where the arm stands, then home."""
    from box_opening.runtime.runner import Runner

    real, refused = Runner._refusal, []

    def refusal(self, leg):
        if leg.name == "place:retreat" and not refused:
            refused.append(leg)
            return "the arm is 0.06 rad from the start"
        return real(self, leg)

    monkeypatch.setattr(Runner, "_refusal", refusal)
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    out = capsys.readouterr().out
    assert len(refused) == 1 and "STOP: the fingers did not open at the table" not in out
    assert rec.events[-2:] == ["place:retreat", "home"]  # its line from where the arm stands flown, then home
    assert ctx.client.lets_go == []


def test_a_press_only_run_chooses_no_lid_spot(ctx, monkeypatch, tmp_path, capsys):
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4)], extent=SMALL, press_only=True)
    assert code == 0 and ctx.lid_drop is None and not [r for r in rows if r["leg"] == "lid_spot"]
    assert "spot-stop" not in rec.events


def test_a_clear_spot_the_scene_camera_sees_is_where_the_lid_goes_after_the_lift(ctx, monkeypatch, tmp_path, capsys):
    """(2026-12-07: the lid lands outside the box's no-land ring, the liberal spots' nearest since the owner's
    2026-12-04 (5200dcd: from no_land_radius out, 0.125 m for the pink canister); it was lid_place_min_clear,
    0.198.)"""
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), one_motion=False
    )
    assert code == 0
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["tier"] == "clear" and spot["mapped"] is True and "wrist_points" not in spot  # no wrist look
    assert "where the cameras see room for it and the hand" in capsys.readouterr().out
    d = math.hypot(ctx.lid_drop.xyz[0] - BOX_XY[0], ctx.lid_drop.xyz[1] - BOX_XY[1])
    assert d >= rlo.no_land_radius(ctx.model) - 1e-9  # outside the box's no-land ring
    assert not [r for r in rows if r["leg"] == "seen_obstacles"]  # the map is the mission's: no planner world gets it


def test_with_nothing_but_what_stands_round_the_box_the_lid_goes_back_on_the_box(ctx, monkeypatch, tmp_path, capsys):
    """Something standing all round the box, as far as the hand reaches (_wall): until 2026-11-17
    "nothing reads clear ... the most room seen" set the lid down on top of it, or (16:40) in front of
    the table's edge. No spot has table the cameras measured under the whole lid: the lid is taken
    nowhere. It goes back on the box, and the run says why."""
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_wall(_table()), one_motion=False
    )
    assert code == 1 and "lid:carry" not in rec.events and "place:open" not in rec.events
    after = rec.events[rec.events.index("spot-stop") + 1 :]
    assert after[:4] == ["lid:back-over", "lid:put-back", "lid:release", "lid:rise-off"] and after[-1] == "home"
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert (
        spot["xyz"] is None and spot["table"]["off_table"] > 0 and "on what stands there" in spot["table"]["first_off"]
    )
    # ... having looked wider first (owner 2026-11-19): the table past the wall is bare and measured, but
    # the wall, taller than the lid is carried, stands in the lid's way to every place on it
    assert spot["searched"] == ["the tiers", "wider"] and spot["table"]["blocked"] > 0
    out = capsys.readouterr().out
    assert "looking wider — the whole of the table the cameras measured" in out
    assert "PUT BACK: no carry plans to a spot on the table the cameras measured (of the spots looked at, " in out
    assert "not on the table the cameras measured" in out and "with something standing in the lid's way there" in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")


def test_with_no_camera_data_the_lid_is_taken_nowhere_and_goes_back_on_the_box(ctx, monkeypatch, tmp_path, capsys):
    """No camera's points of the table at all (it was "no camera shows the table: beside the box", a
    spot derived from the box alone, in the bench's zone): nothing measured a table this run, so the
    lid has nowhere it may be let go, whatever extent is on record. Lifted, looked for a spot with the
    wrist, none: back on the box."""
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=None
    )
    assert code == 1 and "place:open" not in rec.events and "lid:carry" not in rec.events
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert (spot["xyz"], spot["tier"], spot["mapped"]) == (None, None, False)
    assert "no camera's map shows the table there" in spot["table"]["first_off"]
    out = capsys.readouterr().out
    assert "PUT BACK: no carry plans to a spot on the table the cameras measured" in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")


def test_the_lids_spot_is_chosen_before_the_press_and_the_carry_flies_there_with_no_wrist_look(
    ctx, monkeypatch, tmp_path, capsys
):
    """Owner 2026-12-03: the drop-off spot is mapped and checked BEFORE the press, on the scene camera's map,
    with no wrist look. Run 20261203-204746 chose it after the lift (the lid's spot map after the press,
    then the wrist's look with the lid lifted), found none whose carry planned, and put the lid back on the
    box it had opened. The scene camera's table round the box, nothing on it: the spot is chosen, its carry
    from where the lift will end and home after it planned, before the arm moves at all; the lid goes there
    in the one motion from the close, no stop and no look, the hand coming down with its wrist camera toward
    the box. With no spot whose carry plans the run ends before the arm reaches out (no_spot), the box shut."""
    from box_opening import node

    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), spot_before=True
    )
    assert code == 0 and "spot-stop" not in rec.events
    assert [names for names, _g in _executions(rec)][-3:] == [CLOSE + CARRY, RELEASED, HOMED]
    legs = [r["leg"] for r in rows]
    assert legs.index("lid_spot_before") < legs.index("reach:look")  # chosen before anything moved
    (before,) = (r for r in rows if r["leg"] == "lid_spot_before")
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert before["why"] is None and before["tier"] == "clear" and before["mapped"] is True
    assert spot["xyz"] == pytest.approx(before["xyz"]) and spot["chosen"] == "before the press, with the scene camera"
    assert not [r for r in rows if r["leg"] in ("spot_look", "lid_look_again")]  # no wrist look, ever
    # the set-down's hand turned so its wrist camera heads to the box
    _kind, _hover, quat = rec.legs["lid:carry"].target
    toward = math.atan2(BOX_XY[1] - spot["xyz"][1], BOX_XY[0] - spot["xyz"][0])
    assert abs(math.remainder(rlo.camera_heading(quat) - toward, 2 * math.pi)) < 1e-6
    out = capsys.readouterr().out
    assert "LID SPOT, chosen before the press on the scene camera's map: [" in out
    # no spot whose carry plans: the run ends before the arm reaches out, nothing pressed, said as no_spot
    sent = len(ctx.client.executed)
    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path / "none",
        [(BUTTON, 0.4), (UP, 9.0)],
        extent=ROOMY,
        scene=_table(),
        spot_before=True,
        refuse_carry=True,
    )
    assert code == 1 and rec.events == [] and len(ctx.client.executed) == sent and ctx.lid_spot is None
    (before,) = (r for r in rows if r["leg"] == "lid_spot_before")
    assert before["xyz"] is None and before["refused"].count("IK_FAIL") >= rlo.CARRY_TRIES
    out = capsys.readouterr().out
    assert "STOP: no spot for the lid on the table the scene camera measured (" in out
    assert out.rstrip().endswith("the arm has not reached out, nothing was pressed")
    err = node.error_for("open_box", code, out.splitlines())
    assert (err.error_code, err.recoverable) == ("no_spot", True)


def test_the_hand_heads_its_wrist_camera_toward_the_box_at_the_set_down(ctx):
    """Owner 2026-12-03: at the set-down the hand's turn has its wrist camera on the box's side, heading from
    where the lid is set down to the box's centre: it never leads into table the scene camera did not map.
    The set-down comes down so turned at every spot (toward_bowl, press_demo.place_quat); the grip closes at
    the hand's own attitude and the hand turns on the carry, as far as carry_turn says (owner 2026-12-04:
    the on-flatbot test of the grip and the carry). And on the carry the camera's room is asked where it
    really is (camera_on_path), not as the disc a hand that may turn any way sweeps: run 20261203-204746
    refused every carry with that disc, over the box's middle, 100 mm from a 0.6 m cabinet."""
    from box_opening.geometry import yaw_about_world_z
    from box_opening.perception import clear_table
    from box_opening.tasks import press_demo as pd

    ctx.model = ContainerModel.load(PINK)
    box = (0.62, -0.08)
    ctx.cpose = ContainerPose(xyz=(*box, 0.16), yaw=0.0)
    stroke = rp.reach_quat(ctx.model, box, 30.0)
    for spot in [(0.63, -0.30), (0.85, -0.10), (0.45, -0.12), (0.62, 0.15), (0.40, -0.30)]:
        toward = math.atan2(box[1] - spot[1], box[0] - spot[0])
        d = rlo.toward_bowl(ctx, ContainerPose(xyz=(*spot, 0.16), yaw=0.0))
        assert abs(math.remainder(rlo.camera_heading(pd.place_quat(ctx.model, d)) - toward, 2 * math.pi)) < 1e-9
        # the carry's turn: the gripping hand turned that far about the vertical heads its camera so
        turned = yaw_about_world_z(list(stroke), rlo.carry_turn(ctx, stroke, d))
        assert abs(math.remainder(rlo.camera_heading(turned) - toward, 2 * math.pi)) < 1e-9
    # a LeanSpot's hand faces the spot from the arm whatever its yaw: left as it is
    lean = rlo.LeanSpot(xyz=(0.63, -0.30, 0.16), yaw=0.0, lean_deg=20.0)
    assert rlo.toward_bowl(ctx, lean) is lean
    # the carry from over the box's middle, a 0.6 m thing standing 110 mm beside it (the 12-03 cabinet)
    pts = _table()
    beside = (pts[:, 1] - BOX_XY[1] > 0.11) & (pts[:, 1] - BOX_XY[1] < 0.30) & (abs(pts[:, 0] - BOX_XY[0]) < 0.2)
    pts[beside, 2] = TABLE_Z + 0.6
    tmap = clear_table.table_map([(pts, TABLE_Z)], BOX_XY)
    away = (BOX_XY[0], BOX_XY[1] - 0.25)
    room, what, _at = clear_table.carry_clearance_fast(tmap, BOX_XY, away, 0.0525, 0.27, 0.025)
    assert room < 0.0 and what == "the wrist camera"  # the disc of a hand that may turn any way
    room, what, _at = clear_table.carry_clearance_fast(tmap, BOX_XY, away, 0.0525, 0.27, 0.025, camera=False)
    assert room > 0.0  # the lid and the fingers pass: the camera is asked where it is, along the path


def test_nothing_clear_the_scene_camera_sees_still_sets_the_lid_down_at_the_most_room_in_one_motion(
    ctx, monkeypatch, tmp_path, capsys
):
    """Nothing reads clear — every spot has a part of the hand nearer something than its margin
    asks — but the table is measured and bare under the lid and the hand: the spot with the most
    room is still where the lid goes (the fallback of 2026-10-28), in one motion."""
    from box_opening.perception.clear_table import Spot

    def short(m, cpose, worlds, tmap, table_z, judged_out=None, hand_at=None, cache=None):
        if judged_out is not None:
            judged_out.extend(
                Spot((BOX_XY[0] - 0.10, BOX_XY[1] + dy), 0.0, room, "the wrist camera", 0.0)
                for dy, room in ((0.20, -0.012), (-0.20, -0.004), (0.24, -0.030))
            )
        return [], "nowhere has room for the lid and the hand among what the cameras see"

    monkeypatch.setattr(rlo, "lid_spots", short)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY)
    assert code == 0 and [names for names, _g in _executions(rec)][-3:] == [CLOSE + CARRY, RELEASED, HOMED]
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["tier"] == "most room" and spot["xyz"][:2] == pytest.approx([BOX_XY[0] - 0.10, BOX_XY[1] - 0.20])
    out = capsys.readouterr().out
    assert "nothing reads clear" in out and "the wrist camera 4 mm short" in out and "STOP" not in out
    assert out.rstrip().endswith("arm home")


def test_a_spot_home_does_not_plan_from_after_the_set_down_is_passed_over(ctx, monkeypatch, tmp_path):
    """2026-10-29 14:45: after the set-down j6 stood 0.09 rad from its
    limit and home would not plan from there: the arm held the lid's spot.
    Home after the set-down is planned with the carry, while the hand
    comes down to the knob: a spot it does not plan from is passed over,
    the next one's carry and home planned, and the lid goes there in one
    motion."""
    real, asked = rlo.plan_home_after, []

    def home_after(ctx_, cfg_, carry):
        asked.append(carry.drop)
        if len(asked) == 1:
            return None, "home after the set-down (planning failed for home: MotionGenStatus.INVALID_START_STATE)"
        return real(ctx_, cfg_, carry)

    monkeypatch.setattr(rlo, "plan_home_after", home_after)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY)
    assert code == 0 and [names for names, _g in _executions(rec)][-3:] == [CLOSE + CARRY, RELEASED, HOMED]
    assert len(asked) == 2 and not rlo._same_spot(asked[0], asked[1])
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert "home after the set-down" in spot["refused"]
    assert spot["xyz"][:2] == pytest.approx(list(asked[1].xyz[:2]), abs=1e-4) and ctx.lid_drop is asked[1]


@pytest.mark.parametrize("one_motion", [True, False], ids=["the spot chosen ahead", "the spot chosen after the lift"])
def test_what_flies_from_the_lift_s_top_stopped_part_way_holds_the_lid_and_lets_go(
    ctx, monkeypatch, tmp_path, capsys, one_motion
):
    """The clear is one goal from the lift's top, the 7th: after the grip's way in, its watched last stretch and
    the lift (the spot chosen after the lift); the spot chosen ahead, the lift, the clear, the carry and the
    set-down are one goal from the close, the 6th (since 2026-12-04: the fingers read on the way up). Stopped
    part way by the driver, the arm holds the lid where it stopped and the springs let go (rp.let_go) once it
    has: exit 1, nothing more sent — no put-back, no release, no home."""
    goal = 6 if one_motion else 7
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], ends={goal: trp.STOPPED}, one_motion=one_motion
    )
    assert code == 1 and len(ctx.client.executed) == goal and ctx.client.lets_go == [goal]
    assert not [r for r in rows if r["leg"] == "lid_put_back"] and "place:open" not in rec.events
    said = "the lid's way from the box to the table" if one_motion else "the clear from the lift's top"
    assert "STOP: %s stopped during" % said in capsys.readouterr().out


def test_a_lift_stopped_part_way_says_the_lid_is_in_the_fingers_and_lets_go(ctx, monkeypatch, tmp_path, capsys):
    """The lift to the set-down (the 6th goal: one since 2026-12-04) stopped part way by the driver, before the
    fingers' verdict on the way up: the knob was held at the close, and the record says the lid is in the
    fingers before the STOP, as it did with the close and all after it one execution — so the node's result
    says the lid is still in them and the world state is told the gripper holds it. The springs let go;
    nothing more flies."""
    from box_opening import node

    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], ends={6: trp.STOPPED})
    assert code == 1 and len(ctx.client.executed) == 6 and ctx.client.lets_go == [6]
    assert not [r for r in rows if r["leg"] in ("lift_top", "reach_setdown")]
    assert [r["ok"] for r in rows if r["leg"] == "reach_grip_result"] == [True]
    out = capsys.readouterr().out
    assert out.index("LID GRIPPED") < out.index("STOP: the lid's way from the box to the table stopped during ")
    track = node.Tracker("open_box")
    for row in rows:
        track.add(row)
    assert track.held


def test_the_room_judged_while_the_press_flew_is_the_box_s_only_where_it_still_stands():
    """The room is judged round the box where ctx.cpose had it: the box
    since put elsewhere (a re-aim), or the judging failed, it is judged
    again."""
    room = rlo.Room(at=(0.5, -0.4, 0.2))
    here = SimpleNamespace(cpose=ContainerPose(xyz=(0.5, -0.4, 0.2), yaw=0.0))
    assert rlo.room_for(here, room) is room and rlo.room_for(here, None) is None
    moved = SimpleNamespace(cpose=ContainerPose(xyz=(0.505, -0.4, 0.2), yaw=0.0))
    assert rlo.room_for(moved, room) is None
    room.at = None
    assert rlo.room_for(here, room) is None


def test_a_ctrl_c_stops_the_lookahead_between_two_spots_and_while_it_waits_for_the_room(ctx, monkeypatch):
    """The grip's lookahead (carry_ahead) checks the abort flag before each spot's carry and
    each reach check, and while it waits for the room judged during the press: a Ctrl+C there
    goes out at once, never after the rest of the planning."""
    import threading
    import time

    from box_opening.runtime.abort import AbortFlag, LookaheadAborted

    ctx.client._abort = AbortFlag()
    ctx.client._abort.requested = True
    planned = []
    monkeypatch.setattr(rlo, "plan_carry", lambda *a, **k: planned.append(1) or (None, "x"))
    monkeypatch.setattr(rlo, "spot_candidates", lambda *a, **k: iter([(SimpleNamespace(xyz=(0.5, 0.0, 0.2)), "t", "")]))
    monkeypatch.setattr(rlo, "spot_map", lambda *a, **k: None)
    monkeypatch.setattr(rlo, "_table_z", lambda *a, **k: 0.2)
    with pytest.raises(LookaheadAborted):
        rlo.carry_ahead(ctx, load_press_demo(PINK), (None, None, None, None), [0.0] * 7)
    assert planned == []
    room = rlo.Room(at=tuple(float(v) for v in ctx.cpose.xyz))
    done = threading.Event()
    room.thread = threading.Thread(target=done.wait, args=(5.0,), daemon=True)
    room.thread.start()
    t0 = time.monotonic()
    with pytest.raises(LookaheadAborted):
        rlo.room_for(ctx, room)
    assert time.monotonic() - t0 < 1.0  # not the room's 5 s
    done.set()


def test_the_carry_search_in_two_parts_finds_what_carry_ahead_does_and_plans_only_in_its_second(ctx, monkeypatch):
    """Sweep motion_timing-g-06: the grip's lookahead split at a plan
    boundary. CarrySearch.start finds the first spot the hand reaches and
    plans nothing; finish plans the carry and home there, trying the next
    spots where they are refused — the same answer carry_ahead gives in one
    go (it is the two, one after the other)."""
    cfg = load_press_demo(PINK)
    spots = [(SimpleNamespace(xyz=(0.5 + 0.01 * i, 0.0, 0.2), yaw=0.0), "clear", "says %d" % i) for i in range(4)]
    asked, plans = [], []

    def candidates(*a, **k):
        for s in spots:
            asked.append(s[2])
            yield s

    def carry(ctx_, cfg_, q, drop, **kw):
        plans.append(drop.xyz[0])
        return (None, "refused") if drop.xyz[0] < 0.515 else (SimpleNamespace(legs=[], retreat=[]), None)

    monkeypatch.setattr(rlo, "spot_candidates", candidates)
    monkeypatch.setattr(rlo, "spot_map", lambda *a, **k: None)
    monkeypatch.setattr(rlo, "_table_z", lambda *a, **k: 0.2)
    monkeypatch.setattr(rlo, "plan_carry", carry)
    monkeypatch.setattr(rlo, "plan_home_after", lambda ctx_, cfg_, c: (["home"], None))
    eyes = (None, None, None, None)
    search = rlo.CarrySearch(ctx, cfg, eyes, [0.0] * 7, home=True).start()
    assert asked == ["says 0"] and plans == []  # the first spot found, nothing planned
    got = search.finish()
    assert plans == pytest.approx([0.5, 0.51, 0.52]) and asked == ["says 0", "says 1", "says 2"]
    assert got.drop.xyz[0] == pytest.approx(0.52) and got.home == ["home"] and len(got.refused) == 2
    asked.clear()
    plans.clear()
    once = rlo.carry_ahead(ctx, cfg, eyes, [0.0] * 7, home=True)
    assert (once.drop.xyz, once.tier, once.refused, once.home) == (got.drop.xyz, got.tier, got.refused, got.home)
    # the rise's half with no lift hands that on; the way down's makes nothing of it
    assert rlo.grip_ahead_down((None, "no lift", None)) == (None, "no lift", None)


@pytest.mark.parametrize("cameras_z, setdown_z", [(0.20, 0.22), (0.22, 0.20)])
def test_the_carry_planned_ahead_is_asked_over_the_higher_table_with_the_grip_it_is_planned_for(
    ctx, monkeypatch, cameras_z, setdown_z
):
    """The first carry planned ahead of the lift (CarrySearch) is asked its path on the map the spot was
    chosen on, over the table the set-down goes by or the cameras' where that stands higher (the less room),
    as the carry chosen after the lift is (SpotSearch.way), the lid as it hangs where the clear ends — and
    the canister against the lid's top as THIS grip takes it (`q_grip`): ctx.lid_lifted is not set until
    the close, and on a second attempt it is the last attempt's lift."""
    cfg = load_press_demo(PINK)
    spot = (SimpleNamespace(xyz=(0.5, 0.0, 0.2), yaw=0.0), "clear", "says")
    kws = []
    monkeypatch.setattr(rlo, "spot_candidates", lambda *a, **k: iter([spot]))
    monkeypatch.setattr(rlo, "spot_map", lambda *a, **k: "the map")
    monkeypatch.setattr(rlo, "_table_z", lambda *a, **k: cameras_z)
    monkeypatch.setattr(rlo, "setdown_table_z", lambda ctx_, table_z, fix, q_grip=None: (setdown_z, None))
    from box_opening.tasks import press_demo as pd

    monkeypatch.setattr(pd, "keep_out_counter", lambda *a, **k: None)
    monkeypatch.setattr(rlo, "plan_carry", lambda ctx_, cfg_, q, d, **kw: kws.append(kw) or (None, "no"))
    monkeypatch.setattr(ctx, "lid_lifted", SimpleNamespace(q_grip=[0.9] * 7), raising=False)  # the last attempt's
    q_end, q_grip = [0.1] * 7, [0.2] * 7
    rlo.CarrySearch(ctx, cfg, (None, None, None, None), q_end, q_grip=q_grip).start().finish()
    ((kw,),) = [kws]
    way = kw["way"]
    assert kw["first"] is True and way.tmap == "the map" and way.held == pytest.approx(q_end)
    assert way.table_z == pytest.approx(max(cameras_z, setdown_z))
    assert way.q_grip == pytest.approx(q_grip)  # this grip's, not the last attempt's


def test_no_carry_that_plans_puts_the_lid_back_on_the_box_and_goes_home(ctx, monkeypatch, tmp_path, capsys):
    """Every spot the hand reaches refused by the planner (CARRY_TRIES of the
    tiers', then as many of the whole table's): the
    arm stands holding the lid over the box. It does not stay there: the lid
    goes back where it came from, back over the box and straight down to
    where the knob was held, the fingers open, the hand rises off the knob
    and goes home. Exit 1 (the lid did not come off), the arm home."""
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, refuse_carry=True
    )
    assert code == 1 and "lid:carry" not in rec.events and "place:open" not in rec.events
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    # ... CARRY_TRIES of the tiers' spots, and as many more of the wider search's (owner 2026-11-19)
    assert spot["xyz"] is None and spot["refused"].count("IK_FAIL") == 2 * rlo.CARRY_TRIES
    assert spot["searched"] == ["the tiers", "wider"]
    after = rec.events[rec.events.index("spot-stop") + 1 :]
    assert after[:4] == ["lid:back-over", "lid:put-back", "lid:release", "lid:rise-off"] and after[-1] == "home"
    (back,) = (r for r in rows if r["leg"] == "lid_put_back")
    assert back["ok"] is True and back["why"].startswith("no carry plans to a spot on the table the cameras measured")
    assert ctx.lid_lifted is None and not ctx.client.lets_go  # out of the fingers; nothing stopped part way
    out = capsys.readouterr().out
    assert "PUT BACK: no carry plans to a spot on the table the cameras measured" in out
    assert "the lid is back on the box, and the arm is home" in out and "the arm holds" not in out.split("PUT BACK")[-1]


def test_a_carry_the_run_refuses_before_it_starts_puts_the_lid_back(ctx, monkeypatch, tmp_path, capsys):
    """The carry refused by the run's own checks before anything went out
    (here its start gate): the arm stands at the clear holding the lid, and
    the lid goes back on the box, as when no carry plans."""
    from box_opening.runtime.runner import Runner

    real = Runner._refusal
    monkeypatch.setattr(
        Runner,
        "_refusal",
        lambda self, leg: "the arm is 0.06 rad from the start" if leg.name == "lid:carry" else real(self, leg),
    )
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, one_motion=False
    )
    assert code == 1 and "place:open" not in rec.events
    after = rec.events[rec.events.index("place:touch") + 1 :]  # after the carry's legs, refused as one
    assert after[:4] == ["lid:back-over", "lid:put-back", "lid:release", "lid:rise-off"] and after[-1] == "home"
    assert "PUT BACK: the lid's way to the table was refused before it started" in capsys.readouterr().out


def _carry_ends(ctx, monkeypatch, progress, message="goal rejected by the driver"):
    """The carry after the spot look (the first goal sent after it) ends "failed" at `progress` with the
    client's `message`, as for a goal the driver rejected (0.0: nothing went out) or one it stopped part
    way. The arm stays where it stood."""
    looked, real = [], ctx.client.execute

    def execute(traj_, *a, **k):
        if looked == [True]:
            looked.append(False)
            return "failed", {"message": message, "progress": progress, "torque_peak": 0.0}
        return real(traj_, *a, **k)

    monkeypatch.setattr(ctx.client, "execute", execute)
    return lambda: looked.append(True)


@pytest.mark.parametrize(
    "message",
    [
        "goal rejected by the driver (its link to the arm down, a contact stop latched, a stream session open)",
        "no fresh /joint_states — refusing to send a trajectory",
    ],
    ids=["turned down by the driver", "never sent by the client"],
)
def test_a_carry_the_driver_turns_down_or_the_client_never_sends_stops_the_run_with_the_arm_holding_the_lid(
    ctx, monkeypatch, tmp_path, capsys, message
):
    """PR #87 review C5: only a carry the run's own checks refused puts the lid back on the box. One the
    driver turned down (failed, no progress), or the client gave up before sending, moved nothing, but the
    way back is not sent unasked with the lid in the air: the run stops, the arm standing at the clear
    holding the lid, the springs not let go, as on dev."""
    from box_opening import node

    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0)],
        extent=ROOMY,
        one_motion=False,
        at_spot_stop=_carry_ends(ctx, monkeypatch, 0.0, message),
    )
    assert code == 1 and rec.events[-1] == "place:touch"  # nothing after the carry's legs
    assert not [r for r in rows if r["leg"] == "lid_put_back"] and ctx.client.lets_go == []
    out = capsys.readouterr().out
    assert "STOP: the lid's way to the table did not start during" in out and "PUT BACK" not in out
    assert node.error_for("open_box", code, out.splitlines()).error_code == "arm_holds"


@pytest.mark.parametrize(
    "message",
    [
        "stop_when: the driver did not confirm the stop — check the arm",
        "execution watchdog timeout (240 s)",
        "no result",
    ],
    ids=["a stop not confirmed", "the watchdog", "no result"],
)
def test_a_carry_that_failed_with_no_progress_but_may_have_moved_stops_the_run_and_flies_nothing_more(
    ctx, monkeypatch, tmp_path, capsys, message
):
    """No progress is not proof that nothing moved: a goal the driver took and then lost word of (a stop it
    did not confirm, the watchdog, no result) may be an arm still moving. No line is sent from joints read
    then: the run stops as it did before, the arm holding the lid."""
    code, rec, _chain, _rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0)],
        extent=ROOMY,
        one_motion=False,
        at_spot_stop=_carry_ends(ctx, monkeypatch, 0.0, message),
    )
    assert code == 1 and rec.events[-1] == "place:touch"  # nothing after the carry's legs
    out = capsys.readouterr().out
    assert "STOP: the lid's way to the table did not start during" in out and "PUT BACK" not in out


def test_the_client_starts_every_failure_before_the_driver_takes_a_goal_and_none_after_with_not_taken():
    """The lift's back-out reads the client's words (client.NOT_TAKEN) for a goal the driver never took:
    each "failed" the client gives before the driver accepts a goal starts with one of them, and none it gives
    after does, so a rewording cannot send lines to an arm that may be moving."""
    import inspect
    import re

    from box_opening.runtime import client

    # (the goal is sent by _execute_one since 2026-12-07: execute wraps it for the driver's contact thresholds)
    src = inspect.getsource(client.PlannerClient._execute_one)
    before, after = src.split("send.get_result_async()", 1)
    said = re.compile(r'info\["message"\] = \(?\s*"([^"]*)"')
    assert len(said.findall(before)) == 6 and all(m.startswith(client.NOT_TAKEN) for m in said.findall(before))
    assert said.findall(after) and not any(m.startswith(client.NOT_TAKEN) for m in said.findall(after))


def test_a_carry_the_driver_stops_part_way_still_stops_the_run_with_the_arm_let_go(ctx, monkeypatch, tmp_path, capsys):
    code, rec, _chain, _rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0)],
        extent=ROOMY,
        one_motion=False,
        at_spot_stop=_carry_ends(ctx, monkeypatch, 0.4),
    )
    assert code == 1 and rec.events[-1] == "place:touch"  # nothing after the carry's legs
    assert len(ctx.client.lets_go) == 1
    out = capsys.readouterr().out
    assert "STOP: the lid's way to the table stopped during" in out and "PUT BACK" not in out


@pytest.mark.parametrize(
    "error, put_back",
    [(ValueError("no cells"), True), (KeyboardInterrupt(), False), (rlo.abort.LookaheadAborted("a Ctrl+C"), False)],
    ids=["an error", "a Ctrl+C", "a Ctrl+C while it planned"],
)
def test_an_error_while_the_spot_is_chosen_after_the_lift_puts_the_lid_back_on_the_box(
    ctx, monkeypatch, tmp_path, capsys, error, put_back
):
    """Anything that goes wrong while the spot is chosen with the lid in the fingers and the arm standing
    (here the search of the map) is no spot: the lid goes back on the box, as where none is found, not
    held in the air while the run ends on a traceback. A Ctrl+C there ends the run as ever."""

    def broken(*a, **k):
        raise error

    monkeypatch.setattr(rlo.SpotSearch, "pick", broken)
    flow = (ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    if not put_back:
        with pytest.raises(KeyboardInterrupt):
            _full_flow(*flow, extent=ROOMY, one_motion=False)
        assert "PUT BACK" not in capsys.readouterr().out
        return
    code, rec, _chain, rows = _full_flow(*flow, extent=ROOMY, one_motion=False)
    assert code == 1 and "lid:carry" not in rec.events
    after = rec.events[rec.events.index("spot-stop") + 1 :]
    assert after[:4] == ["lid:back-over", "lid:put-back", "lid:release", "lid:rise-off"] and after[-1] == "home"
    (failed,) = (r for r in rows if r["leg"] == "lid_spot_failed")
    assert failed["why"] == "choosing the lid's spot failed (ValueError: no cells)"
    assert "PUT BACK: choosing the lid's spot failed (ValueError: no cells)" in capsys.readouterr().out


def test_an_error_while_the_next_spot_is_chosen_puts_the_lid_back_on_the_box(ctx, monkeypatch, tmp_path, capsys):
    """The same after a set-down that felt no table, once the lid is back up over the spot it left."""
    real = rlo.SpotSearch.pick

    def pick(self, runner, q, **kw):
        if self.left:
            raise ValueError("no reach")
        return real(self, runner, q, **kw)

    monkeypatch.setattr(rlo.SpotSearch, "pick", pick)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["never", "met"]
    )
    assert code == 1 and len(rec.setdowns) == 1
    after = rec.events[rec.events.index("place:touch") + 1 :]
    assert after[:5] == ["lid:back-up", "lid:back-over", "lid:put-back", "lid:release", "lid:rise-off"]
    assert after[-1] == "home"
    (failed,) = (r for r in rows if r["leg"] == "lid_spot_failed")
    assert failed["why"] == "choosing the next spot failed (ValueError: no reach)"
    assert "PUT BACK: choosing the next spot failed (ValueError: no reach)" in capsys.readouterr().out


def test_an_error_raised_by_the_carrys_own_flight_is_not_taken_for_no_spot(ctx, monkeypatch, tmp_path, capsys):
    """Only the choice of the spot is fenced: an error the carry's flight raises (the arm may be anywhere
    along it) goes on to the run's own handler as it did before, never to a put-back planned from there."""
    looked, real = [], ctx.client.execute

    def execute(traj_, *a, **k):
        if looked == [True]:
            looked.append(False)
            raise RuntimeError("the driver's action server went away")
        return real(traj_, *a, **k)

    monkeypatch.setattr(ctx.client, "execute", execute)
    with pytest.raises(RuntimeError, match="went away"):
        _full_flow(
            ctx,
            monkeypatch,
            tmp_path,
            [(BUTTON, 0.4), (UP, 9.0)],
            extent=ROOMY,
            one_motion=False,
            at_spot_stop=lambda: looked.append(True),
        )
    assert looked == [True, False]  # raised by the carry, the first goal after the spot look
    out = capsys.readouterr().out
    assert "PUT BACK" not in out and "choosing the lid's spot failed" not in out


# 2026-10-29 12:02:48: where the arm stood with the lid lifted, at the spot
# look (the carry's first point), the button its after-look aimed at, and
# the scene camera's table. The carry from there turned the hand 91 deg
# about the vertical (by FK) to a spot with 46 mm to spare, joint_7 151.
AT_1202_SPOT_LOOK = [0.1754, -0.1941, 3.0832, -1.0629, -0.0708, -1.7567, 1.6355]
BUTTON_1202 = (0.6422, -0.009, 0.3117)
TABLE_1202 = 0.2163


def test_the_hands_turn_to_each_spot_is_counted_from_where_the_arm_holds_the_lid(ctx, monkeypatch):
    """Flatbot's own kinematics at 12:02's spot look: the hand faces, by
    FK, within a degree of the reach-out's grip at the button
    (reach_press.reach_quat, what clear_lid_drops takes without the arm).
    spot_candidates counts the hand's turn to each spot from where the FK
    has it face, and says it: on open table it comes down unturned, the
    hand turning ~1 deg. Joint_7 turned on 1.4 rad, the hand faces 80 deg
    otherwise: the spot still comes down with the wrist camera toward the
    box (owner 2026-12-03; it was the quarter turn nearest where the hand
    faced), the turn to it said from where the hand faces. (2026-12-07: under
    the strict spot rules it was written for. The owner's liberal spots of
    2026-12-04 (5200dcd) offer first a spot beside the box, nearer, where the
    hand turns its wrist camera toward the box: there the turn said is that
    spot's own, from where the hand faces.)"""
    from box_opening.geometry import ang_diff, yaw_about_world_z
    from box_opening.perception import clear_table
    from box_opening.runtime.kinematics import mat_to_quat_xyzw
    from box_opening.tasks import press_demo

    chain, _cfg, home = trp._on_flatbot(ctx, monkeypatch)
    ctx.cpose = rp.cpose_for_button(BUTTON_1202, 0.0, ctx.model.button_offset)
    box = ctx.cpose.xyz[:2]
    tmap = clear_table.table_map([(_table(xy=box, z=TABLE_1202), TABLE_1202)], box)
    pressing = clear_table.hand_yaw(ctx.model.press_quat(ctx.cpose.xyz))

    def facing(q):
        return clear_table.hand_yaw(mat_to_quat_xyzw(np.asarray(chain.fk(q)[0], float)))

    grip = clear_table.hand_yaw(rp.reach_quat(ctx.model, BUTTON_1202[:2], 0.0))
    assert abs(math.degrees(ang_diff(facing(AT_1202_SPOT_LOOK), grip))) < 1.0
    liberal, said = next(rlo.spot_candidates(ctx, tmap, TABLE_1202, AT_1202_SPOT_LOOK, seeds=(home,)))[::2]
    own = ang_diff(
        clear_table.hand_yaw(yaw_about_world_z(ctx.model.press_quat(liberal.xyz), liberal.yaw)),
        facing(AT_1202_SPOT_LOOK),
    )
    assert liberal.yaw == pytest.approx(rlo.toward_bowl(ctx, liberal).yaw)
    assert "the hand turns %+.0f deg)" % math.degrees(own) in said
    monkeypatch.setattr(rlo, "LIBERAL_SPOTS", False)
    monkeypatch.setattr(rlo, "NO_LAND_CLEAR_M", rlo.NEAREST_CLEAR_M)
    monkeypatch.setattr(clear_table, "UNSEEN_REFUSES", True)
    drop, tier, says = next(rlo.spot_candidates(ctx, tmap, TABLE_1202, AT_1202_SPOT_LOOK, seeds=(home,)))
    turn = math.degrees(ang_diff(pressing, facing(AT_1202_SPOT_LOOK)))
    assert tier == "clear" and drop.yaw == pytest.approx(rlo.toward_bowl(ctx, drop).yaw) and abs(turn) < 2.0
    assert "the hand turns %+.0f deg)" % turn in says
    turned = list(AT_1202_SPOT_LOOK)
    turned[6] += 1.4
    assert abs(math.degrees(ang_diff(facing(turned), facing(AT_1202_SPOT_LOOK)))) == pytest.approx(80.2, abs=1.0)
    drop, tier, says = next(rlo.spot_candidates(ctx, tmap, TABLE_1202, turned, seeds=(home,)))
    toward = math.atan2(box[1] - drop.xyz[1], box[0] - drop.xyz[0])
    assert tier == "clear" and rlo.camera_heading(press_demo.place_quat(ctx.model, drop)) == pytest.approx(toward)


def test_the_lid_s_carry_is_planned_from_where_the_arm_stood_still(ctx, monkeypatch, tmp_path):
    """The joints the carry is planned from (spot_candidates, plan_carry)
    are read after the wait for a still arm at the lid's stop after the
    lift: not before it, the arm still settling from the lift and the clear."""
    from box_opening.runtime.runner import Runner

    stood = [0.01 * (k + 1) for k in range(7)]
    seen = []

    def still(before):
        ctx.client.live = list(stood)  # the arm came to rest while the run waited for it
        seen.append(("still", before))

    def candidates(ctx_, tmap, table_z, q, seeds=(), reach=None, spot_z=None, passed=None, **more):
        seen.append(("spot_candidates", list(q)))
        yield ContainerPose(xyz=(0.45, -0.25, -0.027), yaw=0.0), "beside the box", "beside the box"

    monkeypatch.setattr(rlo, "spot_map", lambda *a, **k: None)
    monkeypatch.setattr(rlo, "spot_candidates", candidates)
    monkeypatch.setattr(
        rlo, "plan_carry", lambda ctx_, cfg_, q, drop, **_: (seen.append(("plan_carry", list(q))), (None, "refused"))[1]
    )
    eyes = (None, SimpleNamespace(table_z=-0.027), None, None)
    runner = Runner(ctx.client, log_dir=tmp_path)
    monkeypatch.setattr(runner, "wait_still", still)
    assert rlo.choose_and_carry(ctx, load_press_demo(PINK), runner, eyes) == 1
    assert seen == [("still", "the lid's spot"), ("spot_candidates", stood), ("plan_carry", stood)]


def test_the_carry_planned_while_the_lift_flew_is_planned_again_where_the_lids_own_map_keeps_it_out(
    ctx, monkeypatch, tmp_path, capsys
):
    """The carry carry_ahead planned while the lift flew was held out of the boxes in force then; the
    lid's own map, read after the lift (press_demo.keep_out_counter), may show a counter edge the
    scene camera's did not. Where that carry would now go into its keep-out (carry_refusal) it is
    not flown, even to the same spot: the carry is planned again here, against the boxes in force
    now, and the record says why."""
    from box_opening.runtime.runner import Runner

    drop = ContainerPose(xyz=(0.45, -0.25, -0.027), yaw=0.0)
    seen, notes = [], []
    monkeypatch.setattr(rlo, "spot_map", lambda *a, **k: None)
    monkeypatch.setattr(rlo, "spot_candidates", lambda *a, **k: iter([(drop, "clear", "clear")]))
    stale = "place:touch (the cabinet: arm_robotiq_85_base_link 9 mm into cabinet/edge0)"
    monkeypatch.setattr(rlo, "carry_refusal", lambda carry: (seen.append(("checked", carry)), stale)[1])
    monkeypatch.setattr(
        rlo, "plan_carry", lambda ctx_, cfg_, q, d, **_: (seen.append(("plan_carry", d)), (None, "no"))[1]
    )
    ahead = rlo.CarryAhead([float(v) for v in ctx.client.joints()], drop=drop, tier="clear", carry="planned ahead")
    runner = Runner(ctx.client, log_dir=tmp_path)
    monkeypatch.setattr(runner, "note", lambda kind, **kw: notes.append((kind, kw)))
    eyes = (None, SimpleNamespace(table_z=-0.027), None, None)
    assert rlo.choose_and_carry(ctx, load_press_demo(PINK), runner, eyes, ahead=ahead) == 1
    assert seen == [("checked", "planned ahead"), ("plan_carry", drop)]  # the same spot, planned again
    (spot,) = (kw for kind, kw in notes if kind == "lid_spot")
    assert spot["ahead"]["flown"] is False and spot["ahead"]["why"] == "the lid's own map keeps it out: " + stale
    assert "the carry planned while the lift flew is not flown: the lid's own map keeps it out" in (
        capsys.readouterr().out
    )


# ---- the carry planned while the lift flies ------------------------------------


# the scene camera's table, 0.8 m across round the box: room beside it
NEAR = dict(extent=ROOMY, scene=_table(r=0.4))


def _lift_flight(rec):
    """Where the lift's runner.run handed its legs: the plans made while the
    lift and the clear flew are those noted with this many events before."""
    return rec.events.index("lid:clear") + 1


def test_the_carry_planned_while_the_lift_flies_is_flown_where_the_spot_chosen_after_it_is_the_same(
    ctx, monkeypatch, tmp_path, capsys
):
    """13:37 2026-10-29: the arm stood 3.2 s with the lid in the fingers, 2.38
    s of it choosing the spot and planning the carry. While the lift and the
    clear fly, the scene camera's map, its spots the hand reaches and the
    carry to the best are made (carry_ahead) — the one planner call in that
    flight. After the lift the spot look and the map with the wrist's frame
    in it choose the spot as before; it is the same, the arm where the
    clear was to end: that carry flies, no planner call at rest, the
    reach verdicts taken from it. The record says so and what it saved."""
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], one_motion=False, **NEAR
    )
    assert code == 0 and rec.events[-3:] == HOME
    flight = _lift_flight(rec)
    assert [name for name, at in rec.plans if at == flight] == ["lid:carry"]  # the lift's flight: the carry alone
    # nothing planned from the spot look until the carry flies (then home, while it flies)
    assert [name for name, at in rec.plans if flight < at <= rec.events.index("lid:carry")] == []
    assert rec.most_at_once == 1  # never two plans at once
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    ahead = spot["ahead"]
    assert (ahead["flown"], ahead["why"], ahead["off_rad"]) == (True, None, 0.0)
    assert spot["tier"] == "clear" and spot["xyz"] == pytest.approx(ahead["xyz"])
    assert ahead["reused"] >= 1 and ahead["saved_s"] >= 0.0
    assert spot["carry_s"] == 0.0 and spot["ik_s"] == 0.0  # no plan, no reach judged again at rest
    assert all(spot[k] >= 0.0 for k in ("map_s", "candidates_s"))
    assert "the carry planned while the lift flew goes" in capsys.readouterr().out


@pytest.mark.parametrize("push, flown", [(0.03, True), (0.05, False)])
def test_the_carry_planned_while_the_lift_flies_is_flown_only_from_where_it_starts(
    ctx, monkeypatch, tmp_path, push, flown
):
    """The arm stands `push` rad on joint_2 off where the clear was to end
    when the spot look is done: within DRIFT_REPLAN_RAD the carry planned
    ahead flies, as the runner flies any planned leg from there; beyond,
    the carry is planned from where the arm stands and the reach of each
    spot judged again — a plan from somewhere else is never flown."""
    from box_opening.constants import DRIFT_REPLAN_RAD

    def pushed():
        ctx.client.live[1] += push  # while the spot look waited

    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0)],
        one_motion=False,
        at_spot_stop=pushed,
        **NEAR,
    )
    assert code == 0
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    ahead = spot["ahead"]
    assert ahead["off_rad"] == pytest.approx(push) and ahead["flown"] is flown
    carries = [at for name, at in rec.plans if name == "lid:carry"]
    assert len(carries) == (1 if flown else 2)
    start = rec.legs["lid:carry"].traj.points[0].positions
    here = ctx.client.exec_starts[-3]  # the carry's execution, before the retreat's and home's
    assert max(abs(a - b) for a, b in zip(start, here, strict=False)) <= DRIFT_REPLAN_RAD
    if not flown:
        assert ahead["why"].startswith("the arm stands 0.050 rad from where it was planned from")
        assert ahead["reused"] == 0 and spot["ik_s"] >= 0.0 and spot["carry_s"] >= 0.0


def test_after_a_grip_once_more_the_carry_is_the_one_planned_while_its_own_lift_flew(ctx, monkeypatch, tmp_path):
    """A first close on air returns before its lift: nothing is planned
    ahead for it. The grip once more lifts the lid, and the carry planned
    while that lift flew is the one flown — one carry plan in the run."""
    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)],
        knuckle=[AIR, KNOB_ON],
        one_motion=False,
        **NEAR,
    )
    assert code == 0 and rec.events.count("grip:close") == 2
    second_lift = len(rec.events) - rec.events[::-1].index("lid:clear")  # events before the second lift's plans
    assert [at for name, at in rec.plans if name == "lid:carry"] == [second_lift]
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["ahead"]["flown"] is True and rec.most_at_once == 1


def test_a_lookahead_result_is_told_how_long_its_host_stood_for_it():
    """The grip's lookahead (lift, why, CarryAhead) or the lift's
    (CarryAhead): the CarryAhead learns its host's stand at its end
    (Runner.lookahead_stood_s), for the lid_spot row."""
    from types import SimpleNamespace

    placed = rlo.CarryAhead([0.0] * 7)
    got = rlo._lookahead(SimpleNamespace(lookahead_result=("lift", None, placed), lookahead_stood_s=0.31))
    assert got == ("lift", None, placed) and placed.host_stood_s == 0.31
    alone = rlo.CarryAhead([0.0] * 7)
    assert rlo._lookahead(SimpleNamespace(lookahead_result=alone, lookahead_stood_s=0.02)) is alone
    assert alone.host_stood_s == 0.02
    assert rlo._lookahead(SimpleNamespace(lookahead_result=(None, "no lift", None), lookahead_stood_s=0.5)) == (
        None,
        "no lift",
        None,
    )
    assert rlo._lookahead(SimpleNamespace(lookahead_result=None)) is None  # a runner that keeps no stand


def test_a_spot_is_the_carry_planned_ahead_s_own_within_a_centimetre_and_the_same_turn():
    a = ContainerPose(xyz=(0.60, -0.32, 0.216), yaw=0.0)
    assert rlo._same_spot(a, ContainerPose(xyz=(0.607, -0.327, 0.216), yaw=2 * math.pi))
    assert not rlo._same_spot(a, ContainerPose(xyz=(0.611, -0.32, 0.216), yaw=0.0))
    assert not rlo._same_spot(a, ContainerPose(xyz=(0.60, -0.32, 0.216), yaw=math.pi / 2))
    assert rlo._spot_key(a) == rlo._spot_key(ContainerPose(xyz=(0.60001, -0.32, 0.3), yaw=2 * math.pi))


def test_the_fingers_close_on_the_knob_as_the_way_down_ends_and_are_read_on_the_way_up(ctx, monkeypatch, tmp_path):
    """16:23 2026-10-28: grip:close went out about 30 ms after the way down to the knob "arrived", the arm 2.3 mm
    off its end, and from then until 2026-12-04 it went out only once the arm stood still (Leg.send_when_still).
    Owner 2026-12-04 (implement all speed-ups: no standing wait longer than needed): the close goes out as the way
    down ends — the pads take ~0.3 s from the pre-shape to the knob, longer than the hand's last millimetres of
    settling — blocking and judged by the grip band as before. The watched last stretch down (grip_down) still
    starts from rest, noted 'still' before grip:down — the open that rode the way in joined before it (review of
    2026-12-02). And with the carry planned ahead, the fingers are read as the lift and the clear fly (LiftSlip:
    the knuckle in every /joint_states message), not standing at the lift's top (LIFT_TOP_STILL_READS there,
    until then). Nothing else waits so: home flies in the run's own mode, impedance (core.as_home)."""
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 0
    assert [name for name, lg in rec.legs.items() if lg.send_when_still] == []
    # after the look, the way in, the way back and the way in to over the knob, before its last stretch: no more;
    # the knuckle read as the close, the lift and all after it went out (the 6th goal) and flew, no more
    assert ctx.client.stills == [4] and ctx.client.reads and set(ctx.client.reads) <= {5, 6}
    assert len(ctx.client.reads) < rlo.LIFT_TOP_STILL_READS
    legs = [r["leg"] for r in rows]
    stills = [i for i, name in enumerate(legs) if name == "still"]
    assert [rows[i]["before"] for i in stills] == ["grip:down"]
    assert legs.index("grip:open") < stills[0] < legs.index("grip:down") < legs.index("grip:close")


# ---- flatbot's URDF: the five boxes of the owner's brief ------------------------

FLATBOT_BOXES = [(0.51, -0.27), (0.57, -0.19), (0.716, -0.13), (0.668, -0.33), (0.60, -0.49)]
LID = 0.3125  # 16:23's lid; the scene's table ~0.10 below it


def _held_at_bottom(chain, stroke, top_z, cfg):
    """The press leg's sample whose pads stand nearest the button's bottom:
    where the spring holds the arm on a button that stops it there."""
    pts = stroke.legs[-1][1]
    bottom = top_z - cfg.button_travel_m
    return min(pts, key=lambda q: abs(dp._pads_z(chain, q) - bottom))


def _plan_by_ik(chain, home):
    """rp._plan_motion's stand-in on flatbot: the planner stood in for by
    the arm's IK, a goal it reaches flown as two points."""

    def plan_ik(ctx_, state, name, target, world, speed):
        if target[0] == "joints":
            q = list(target[1])
        else:
            q = chain.nearest_solution(list(state.joints), target[1], target[2], seeds=(home,))
            assert q is not None, name
        return rp.line_leg(
            ctx_,
            name,
            [list(state.joints), [float(v) for v in q]],
            target[2] if len(target) > 2 else [0, 0, 0, 1],
            speed,
            None,
            world,
        ), state

    return plan_ik


@pytest.mark.parametrize("name", ["ankou_pink", "oxo_pop", "oxo_pop_small"])
def test_the_set_downs_slow_stretch_begins_below_every_containers_hover(name):
    """The carry's hover (Place.hover_for: hover_standoff and a lid over
    where the plan has the lid meet the table, at least) stands above where
    the set-down's slow stretch begins, SETDOWN_SLOW_M over that: the way
    down from it goes down. And the touch's end is under the plan's table,
    SETDOWN_PAST_M: far enough for the watch's rises (3 and 5 mm of the
    reference past the touch) where the table stands as planned, and not so
    far that the lid's own thickness is gone (the fingertips stay over the
    table)."""
    from box_opening.tasks import press_contact as pc

    model = ContainerModel.load("capabilities/box_opening/config/containers/%s.yaml" % name)
    assert model.hover_standoff + model.lid_dims[2] > rlo.SETDOWN_SLOW_M + 0.01
    assert (
        max(pc.CONTACT_RISE_M, pc.CONTACT_SLOW_RISE_M) < rlo.SETDOWN_PAST_M < model.lid_dims[2] - rlo.GRIP_BELOW_LID_M
    )
    assert rlo.SETDOWN_CREDIBLE_M < rlo.SETDOWN_SLOW_M - 0.03  # the settle's 33 mm end above the band


@pytest.mark.parametrize("shortest_walk", [False, True], ids=["today's posture", "the quickest walks' posture"])
@pytest.mark.parametrize("box", FLATBOT_BOXES, ids=["%.3f,%.2f" % b for b in FLATBOT_BOXES])
def test_on_flatbot_the_whole_lid_off_is_reachable_for_every_box_of_the_brief(
    ctx, monkeypatch, tmp_path, box, shortest_walk
):
    """Flatbot's own kinematics, the pink canister's lid at 0.3125: the
    press is proven at 30 deg; from the hold the way back to the look pose
    — the rise and the way down backwards — is one the runner flies; the
    look pose sees the button at the frame's centre ~0.30 m off the lens,
    where the straight-down depth look could not stand (no turned-down hand
    over the far boxes rises the 56-69 mm it needs above the stroke's
    start); the grip comes down to the lid; the lift, the clear, the carry
    (IK standing in for the planner), the set-down and the retreat are
    lines the runner flies; and a spot beside the box is one the hand
    reaches straight down. All of it as well from the posture the look
    takes for the quickest walks where one is quicker (rp.quickest_look,
    run_reach_press's proof; at one of the five): every leg after the look
    starts from it. (2026-12-07: that posture timed with the eases of
    2026-12-03, test_reach_press._eases_of_1203: under the owner's faster ones
    of 2026-12-04 none saves LOOK_POSTURE_GAIN_S at that box.)"""
    from box_opening.runtime.runner import Runner
    from box_opening.tasks import press_demo

    chain, cfg, home = trp._on_flatbot(ctx, monkeypatch)
    button = (box[0], box[1], LID)
    ctx.cpose = rp.cpose_for_button(button, 0.0, ctx.model.button_offset)
    ctx.worlds.table_top_z = LID - 0.10  # the scene camera's table (press_demo.adopt_scene_table)
    if shortest_walk:
        monkeypatch.setattr(rp, "LOOK_POSTURE_BUDGET_S", math.inf)  # every proof, however loaded the machine
        trp._eases_of_1203(monkeypatch)  # (2026-12-07: the walks timed as they were, for (0.668, -0.33)'s elbow)
    plan, why = rp.plan_reach(ctx, cfg, button, home, depth=True, shortest_walk=shortest_walk)
    assert why is None and plan.tilt_deg == 30
    assert plan.look_leg.goal_joints == pytest.approx(plan.look_joints, abs=1e-9)
    if shortest_walk:
        # over the transit and the one walk a run flies since #109 (rp.LOOK_POSTURE_WALKS), one of the five takes
        # another elbow (over three walks two did, 3.1 and 1.8 s quicker: (0.60, -0.49) was the other)
        assert (plan.posture["chosen"] > 0) is (box == (0.668, -0.33)), plan.posture
    way, why, _kind = rp.solve_way_in(ctx, cfg, button, plan.tilt_deg, plan.look_leg.goal_joints)
    assert way is not None, why
    runner = Runner(ctx.client, log_dir=tmp_path)
    q_held = _held_at_bottom(chain, way.stroke, LID, cfg)
    back, kind, why = rlo.way_back_legs(ctx, way, q_held)
    assert kind is None, why
    assert [(lg.name, runner._refusal(lg)) for lg in back] == [(lg.name, None) for lg in back]
    assert back[-1].goal_joints == pytest.approx(rlo._look_joints(way))
    assert len(rlo.merge_groups(back)) == 1  # one execution
    # the look: the button at the frame's centre, ~0.30 m off the lens (the wrist's OAK: K of 10-27's frames)
    R, t = chain.fk(rlo._look_joints(way))
    lens = np.asarray(t) + np.asarray(R) @ np.array([0.0, 0.065, -0.105])
    c = np.asarray(R).T @ (np.asarray(button) - lens)
    assert 0.27 < float(np.linalg.norm(c)) < 0.33 and abs(c[0] / c[2]) < 0.1 and abs(c[1] / c[2]) < 0.1
    if math.hypot(*box) > 0.70:
        # no straight-down depth look at 245 mm from the lid: the hand at the stroke's start rises too little
        R0, t0 = chain.fk(way.stroke.q0)
        lens0 = np.asarray(t0) + np.asarray(R0) @ np.array([0.0, 0.065, -0.105])
        need = 0.245 - (float(lens0[2]) - LID)
        up, _why = chain.straight_line(way.stroke.q0, [t0[0], t0[1], t0[2] + need], way.stroke.quat)
        assert up is None
    # the grip straight from the press: up off the hold onto the stroke's line and down it, lines the runner flies
    rise, down, why = rlo.grip_from_hold_lines(ctx, way, q_held)
    assert why is None, why
    lines = [
        dp.compliant_line(ctx, "grip:rise", rise, way.stroke.quat, 0.55, rlo._full_world(ctx)),
        dp.compliant_line(ctx, "grip:down", down, way.stroke.quat, dp.TOUCH_SPEED, rlo._full_world(ctx)),
    ]
    assert [(lg.name, runner._refusal(lg)) for lg in lines] == [(lg.name, None) for lg in lines]
    assert dp._pads_z(chain, down[-1]) == pytest.approx(
        dp._pads_z(chain, q_held) + rlo.GRIP_LID_ABOVE_HELD_M - rlo.GRIP_BELOW_LID_M, abs=5e-4
    )
    assert dp._pads_z(chain, rise[-1]) == pytest.approx(dp._pads_z(chain, q_held) + rlo.GRIP_RISE_M, abs=5e-4)
    # the grip, from the look pose the way back ends at
    lid_z = rlo.grip_lid_z(LID, dp._pads_z(chain, q_held))
    grip, why = rlo.solve_grip_way(ctx, cfg, button, plan.tilt_deg, back[-1].goal_joints, lid_z)
    assert grip is not None, why
    legs = rp.way_in_legs(ctx, cfg, grip)
    assert [(lg.name, runner._refusal(lg)) for lg in legs] == [(lg.name, None) for lg in legs]
    assert dp._pads_z(chain, legs[-1].goal_joints) == pytest.approx(lid_z - rlo.GRIP_BELOW_LID_M, abs=5e-4)
    # the spot: the first beside the box the hand reaches straight down
    spots = press_demo.lid_drop_candidates(ctx.model, ctx.cpose, LID - 0.10)
    spots = [ContainerPose(xyz=tuple(xyz), yaw=0.0) for xyz, _d in spots]
    reached = [d for d in spots if rlo.drop_reachable(ctx, d, home) is None]
    assert reached, [rlo.drop_reachable(ctx, d, home) for d in spots]

    monkeypatch.setattr(rp, "_plan_motion", _plan_by_ik(chain, home))
    lift, why = rlo.plan_lift(ctx, cfg, legs[-1].goal_joints, grip.stroke.quat)
    assert lift is not None, why
    assert [lg.name for lg in lift.legs] == ["lid:lift", "lid:clear"]
    q_look = lift.legs[-1].goal_joints
    # where the lid goes, from the spot look: the first the hand reaches from there
    drop, tier, _says = next(rlo.spot_candidates(ctx, _bare(monkeypatch, ctx), LID - 0.10, q_look, seeds=(home,)))
    assert tier == "beside the box" and type(drop) is ContainerPose  # straight down: no lean was judged
    carry, why = rlo.plan_carry(ctx, cfg, q_look, drop)
    assert carry is not None, why
    # the way down to SETDOWN_SLOW_M over where the plan has the lid meet the table, the touch on down to
    # SETDOWN_PAST_M under it (cut where the lid meets the table: watch_setdown)
    _quat, contact, _hover = rlo.setdown_poses(ctx, drop)
    _R, t_down = chain.fk(carry.legs[1].goal_joints)
    _R, t_touch = chain.fk(carry.legs[2].goal_joints)
    assert t_down[2] == pytest.approx(contact[2] + rlo.SETDOWN_SLOW_M, abs=5e-4)
    assert t_touch[2] == pytest.approx(contact[2] - rlo.SETDOWN_PAST_M, abs=5e-4)
    assert carry.over_m == rlo.SETDOWN_PAST_M and carry.k_z > 0.0
    home_legs, why = rlo.plan_home_after(ctx, cfg, carry)
    assert home_legs is not None, why
    names = [lg.name for lg in carry.legs + home_legs]
    assert names[:4] == ["lid:carry", "place:down", "place:touch", "place:retreat"] and names[-1] == "home"
    plan_free = [lg for lg in lift.legs + carry.legs + home_legs if lg.name not in ("lid:carry", "home")]
    assert [(lg.name, runner._refusal(lg)) for lg in plan_free] == [(lg.name, None) for lg in plan_free]
    # the close flies on to the set-down: the lift, the clear, the carry and the set-down are one execution,
    # re-timed as a compliant run flies it, that the driver's gates pass
    from box_opening.constants import JOINT_VMAX
    from box_opening.runtime.legs import merge_groups
    from box_opening.runtime.retime import check_like_executor, retime_group

    one = [*lift.legs, *carry.legs]
    assert [[lg.name for lg in g] for g in merge_groups(one)] == [[lg.name for lg in one]]
    ctx.client.compliant = True
    flown, _info = retime_group([lg.traj for lg in one], [lg.speed for lg in one], JOINT_VMAX, runner.retime_params())
    assert check_like_executor(flown, JOINT_VMAX) == []
    # the lid lifted straight up off the rim, then up and back toward the arm, clear of the box's padded volume
    lift_leg, clear = lift.legs
    _R, t_grip = chain.fk(legs[-1].goal_joints)
    _R, t_lift = chain.fk(lift_leg.goal_joints)
    assert t_lift[2] - t_grip[2] == pytest.approx(rlo.lift_off_m(ctx.model), abs=1e-4)
    assert lift.lift_m == pytest.approx(rlo.lift_off_m(ctx.model))  # the full lift, never the shorter one
    assert t_lift[:2] == pytest.approx(t_grip[:2], abs=1e-4)
    _R, t_clear = chain.fk(clear.goal_joints)
    from box_opening.worlds import planned_top_z

    assert t_clear[2] >= planned_top_z(ctx.model, ctx.cpose) + rp.HOME_CLEAR_M
    assert math.hypot(*t_clear[:2]) < math.hypot(*t_lift[:2])  # back toward the arm


def test_on_flatbot_the_grip_closes_at_the_hands_own_yaw_and_the_hand_turns_toward_the_box_on_the_carry(
    ctx, monkeypatch, tmp_path
):
    """Owner 2026-12-04: "instead of turning the gripper towards the box set down angle BEFORE the lid is
    grasped, turn the gripper AS the lid is being set down". #95 turned the hand about the knob before the
    close (GRIP_TURN_TRIES) wherever a spot was chosen before the press and a body model asked the turn. Flatbot's
    own kinematics and body model, a spot chosen beside the box (ctx.lid_spot): the grip from the look pose
    (solve_grip_way) and the grip the spot's carry is planned from (lift_before_press) close at the press
    stroke's own attitude; the carry from the clear's end turns the hand from there to the set-down's, its wrist
    camera toward the box (toward_bowl), its last pose and the set-down's way down so turned; and the carry's
    path is asked of the hand's body where the turning hand really is (hand_way_refusal, every state from the
    grip's heading to the set-down's). With the least turn off (CARRY_TURN_LEAST, 2026-12-07): the full turn
    toward the box's centre, as before (the least turn's own test: ..._the_least_that_keeps_its_wrist_camera_...)."""
    from box_opening.runtime.kinematics import mat_to_quat_xyzw

    monkeypatch.setattr(rlo, "CARRY_TURN_LEAST", False)
    chain, cfg, home = trp._on_flatbot(ctx, monkeypatch)
    _body_on(chain, tmp_path, monkeypatch)
    assert rlo.camera_on_path()  # (what #95's turn about the knob needed, with a spot chosen)
    box = FLATBOT_BOXES[1]
    button = (box[0], box[1], LID)
    table_z = LID - 0.10
    ctx.cpose = rp.cpose_for_button(button, 0.0, ctx.model.button_offset)
    ctx.worlds.table_top_z = table_z
    plan, why = rp.plan_reach(ctx, cfg, button, home, depth=True)
    assert why is None
    way, why, _kind = rp.solve_way_in(ctx, cfg, button, plan.tilt_deg, plan.look_leg.goal_joints)
    assert way is not None, why

    def heading(q):
        return rlo.camera_heading(mat_to_quat_xyzw(np.asarray(chain.fk([float(v) for v in q])[0], float)))

    stroke = rlo.camera_heading(way.stroke.quat)
    monkeypatch.setattr(rp, "_plan_motion", _plan_by_ik(chain, home))
    plain, q_grip, why = rlo.lift_before_press(ctx, cfg, way.stroke, LID)
    assert plain is not None, why
    assert heading(q_grip) == pytest.approx(stroke, abs=1e-4)  # the grip: no turn about the knob
    q_end = [float(v) for v in plain.legs[-1].goal_joints]
    _bare(monkeypatch, ctx)  # (no room judged: the tier beside the box)
    tmap = _standing_ring(box, 0.45, 0.55)  # a low rim round it all: the carry's path is asked of what stands
    drop, tier, says = next(rlo.spot_candidates(ctx, tmap, table_z, q_end, seeds=(home,)))
    toward = math.atan2(box[1] - drop.xyz[1], box[0] - drop.xyz[0])
    turn = rlo.carry_turn(ctx, way.stroke.quat, drop)
    assert abs(math.degrees(turn)) > 20.0, (tier, says, math.degrees(turn))  # a turn worth the name
    ctx.lid_spot = rlo.PressSpot(drop, tier, says, tmap, table_z, turn=turn)
    # the grip from the look pose, a spot chosen: at the stroke's attitude, as the press came down
    q_held = _held_at_bottom(chain, way.stroke, LID, cfg)
    back, kind, why = rlo.way_back_legs(ctx, way, q_held)
    assert kind is None, why
    lid_z = rlo.grip_lid_z(LID, dp._pads_z(chain, q_held))
    grip, why = rlo.solve_grip_way(ctx, cfg, button, plan.tilt_deg, back[-1].goal_joints, lid_z)
    assert grip is not None, why
    assert grip.stroke.quat == pytest.approx(list(grip.down.quat))
    assert heading(grip.stroke.legs[-1][1][-1]) == pytest.approx(rlo.camera_heading(grip.down.quat), abs=1e-4)
    # the carry turns the hand: its path asked where the turning hand is
    asked = []
    hand_way = rlo.hand_way_refusal

    def spy(ctx_, tmap_, pts, z):
        asked.append([heading(q) for q in rlo._path_states(pts)])
        return hand_way(ctx_, tmap_, pts, z)

    monkeypatch.setattr(rlo, "hand_way_refusal", spy)
    got, kept, after, why = rlo._carry_before_press(ctx, cfg, way.stroke, drop, tmap, table_z, (plain, q_grip))
    assert why is None and got == pytest.approx(turn) and kept is not None and after  # (kept for after the press)
    way_ = rlo.LaterWay.over(ctx, tmap, table_z, table_z, q_end, q_grip=q_grip)
    asked.clear()
    carry, why = rlo.plan_carry(ctx, cfg, q_end, drop, way=way_, first=True)
    assert carry is not None, why
    pts = [list(p.positions) for p in carry.legs[0].traj.points]
    assert heading(pts[0]) == pytest.approx(stroke, abs=1e-4)  # from the grip's attitude ...
    for lg in carry.legs:  # ... to the set-down's: the carry's last pose, the way down and the touch
        assert math.remainder(heading(lg.goal_joints) - toward, 2 * math.pi) == pytest.approx(0.0, abs=5e-3)
    assert abs(math.remainder(rlo.camera_heading(carry.quat) - toward, 2 * math.pi)) < 1e-6
    states = asked[-1]  # (the path flown: the planner's, else the walk asked after it)
    assert states[0] == pytest.approx(stroke, abs=1e-4)
    assert math.remainder(states[-1] - toward, 2 * math.pi) == pytest.approx(0.0, abs=5e-3)
    assert len(states) > 2  # every state between, as the arm flies them


def test_the_spot_before_the_press_is_planned_from_where_the_hold_is_likeliest():
    """Owner 2026-12-04 (implement all speed-ups): the carry and home planned before the press fly after it only
    from a grip near the one they were planned from, and the press holds where the pads meet the button. Run 4
    (12-04 21:31:31): the cameras' top 0.2463 over their table at 0.1495; the pink canister 121 mm tall, the pads
    meeting its top FINGERS_PAST_MODEL_M past the point the heights go by: the hold expected at 0.2905 (it held
    them at 0.2850, the hand leaning 5 deg); the cameras' top alone would have put the grip 42.7 mm under the one
    that went. Where the cameras' top stands higher than the model's, theirs."""
    ctx_ = SimpleNamespace(model=ContainerModel.load(PINK))
    stroke = SimpleNamespace(quat=list(trp.DOWN_QUAT))
    assert rlo.expected_hold_z(ctx_, stroke, 0.2463, 0.1495) == pytest.approx(0.1495 + 0.121 + 0.020)
    assert rlo.expected_hold_z(ctx_, stroke, 0.3000, 0.1495) == pytest.approx(0.3000 + 0.020)
    assert rlo.GRIP_AT_EXPECTED_HOLD and rlo.FINGERS_PAST_MODEL_M == pytest.approx(0.020)


def test_on_flatbot_the_carry_and_home_planned_before_the_press_fly_from_a_grip_near_theirs_and_are_planned_again(
    ctx, monkeypatch, tmp_path
):
    """Owner 2026-12-04 (implement all speed-ups; run 4 stood 2.2 s at the rise's top while the planner planned
    again the carry and home choose_spot_before_press had planned). Flatbot's kinematics, a spot beside the box
    chosen before the press from a grip at the lid L (_carry_before_press: its carry and home kept on
    ctx.lid_spot). The grip after the press 5 mm higher ends its lift within DRIFT_REPLAN_RAD of where that carry
    was planned to start: the carry and home fly as planned (CarrySearch, nothing planned) — the carry's path bent
    onto where the lift now ends and ending where it was planned to, its set-down solved again from there (the
    touch SETDOWN_PAST_M under where the lid now meets the table), home after it the one planned (5 mm: 19 mrad
    there). The same grip past a gate narrower than that: planned again, said why (15 mm higher this spot is
    out of the hand's reach from where that lift ends, and nothing is planned at all)."""
    from box_opening.geometry import ang_diff

    chain, cfg, home = trp._on_flatbot(ctx, monkeypatch)
    box = FLATBOT_BOXES[1]
    button = (box[0], box[1], LID)
    table_z = LID - 0.10
    ctx.cpose = rp.cpose_for_button(button, 0.0, ctx.model.button_offset)
    ctx.worlds.table_top_z = table_z
    plan, why = rp.plan_reach(ctx, cfg, button, home, depth=True)
    assert why is None
    planned, plan_ik = [], _plan_by_ik(chain, home)

    def plan_motion(ctx_, state, name, target, world, speed):
        planned.append(name)
        return plan_ik(ctx_, state, name, target, world, speed)

    monkeypatch.setattr(rp, "_plan_motion", plan_motion)
    plain, q_grip, why = rlo.lift_before_press(ctx, cfg, plan.stroke, LID)
    assert plain is not None, why
    q_end = [float(v) for v in plain.legs[-1].goal_joints]
    tmap = _bare(monkeypatch, ctx)
    drop, tier, says = next(rlo.spot_candidates(ctx, tmap, table_z, q_end, seeds=(home,)))
    turn, carry, after, why = rlo._carry_before_press(ctx, cfg, plan.stroke, drop, tmap, table_z, (plain, q_grip))
    assert why is None and carry is not None and after[0].name == "place:retreat" and len(after) > 1
    ctx.lid_spot = rlo.PressSpot(drop, tier, says, tmap, table_z, turn=turn, carry=carry, home=after, q_grip=q_grip)
    eyes = (None, SimpleNamespace(table_z=table_z), SimpleNamespace(top_xyz=None, table_z_scene=None), None)
    for gate, flies in ((rlo.DRIFT_REPLAN_RAD, True), (0.01, False)):
        monkeypatch.setattr(rlo, "DRIFT_REPLAN_RAD", gate)
        dz = 0.005
        lift, q_g, why = rlo.lift_before_press(ctx, cfg, plan.stroke, LID + dz)
        assert lift is not None, why
        q_now = [float(v) for v in lift.legs[-1].goal_joints]
        off = max(abs(ang_diff(a, b)) for a, b in zip(q_now, q_end, strict=True))
        planned.clear()
        got = rlo.CarrySearch(ctx, cfg, eyes, q_now, home=True, q_grip=q_g).start().finish()
        assert got.carry is not None and got.reused is not None and got.reused["flown"] is flies, (dz, off, got.reused)
        if not flies:
            assert off > rlo.DRIFT_REPLAN_RAD and "rad from where the lift now ends" in got.reused["why"]
            assert planned[:1] == ["lid:carry"]  # planned again, as before
            continue
        assert off <= rlo.DRIFT_REPLAN_RAD and got.reused["off_rad"] == pytest.approx(off, abs=1e-3)
        assert planned == [] and got.plan_s == 0.0 and got.home is not None and got.reused["home"]
        pts = [list(p.positions) for p in got.carry.legs[0].traj.points]
        assert pts[0] == pytest.approx(q_now) and pts[-1] == pytest.approx(carry.legs[0].goal_joints)
        assert [lg.name for lg in got.carry.legs] == ["lid:carry", "place:down", "place:touch"]
        _quat, contact, _hover = rlo.setdown_poses(ctx, got.drop, held=q_now, q_grip=q_g)
        z = [float(chain.fk(lg.goal_joints)[1][2]) for lg in got.carry.legs[1:]]
        assert z == pytest.approx([contact[2] + rlo.SETDOWN_SLOW_M, contact[2] - rlo.SETDOWN_PAST_M], abs=1e-3)
        assert got.home[0].name == "place:retreat" and got.home[1:] == after[1:]


@pytest.mark.parametrize("box", FLATBOT_BOXES, ids=["%.3f,%.2f" % b for b in FLATBOT_BOXES])
def test_on_flatbot_the_free_air_lines_fly_faster_under_the_wrists_ceiling_and_stop_nowhere_new(
    ctx, monkeypatch, tmp_path, box
):
    """2026-10-28 16:23: the walks between the tilted look pose and the hand
    turned down over the button — the way in, the way back, the grip's way
    in and its back out — were 15.9 s of the run's 29.4 at FREE_LINE_SPEED.
    A compliant run flies the same lines at COMPLIANT_FREE_LINE_SPEED,
    re-timed as the runner flies them (Runner.retime_params). Flatbot's own
    kinematics, every box of the brief: each execution carrying one — the
    way in, the way back, the grip in, the back out, the lift and the clear,
    the retreat and home (the retreat alone where home first steps a joint
    off its limit, guarded) — timed as the runner flies it, against the
    same lines at FREE_LINE_SPEED under compliant-timing's profile (no
    junction ceiling): it is shorter and stops where it stopped there, no
    more, no less; it meets its legs no faster (2 %: the profile's rounding
    sees the faster samples beyond the junction's three) and asks the
    driver's quintic for no more acceleration than 10 % over what it asked,
    or 10 rad/s^2; the press stroke is entered no faster than before; in no
    interval does a wrist joint run past COMPLIANT_QD_CEILING, nor any other
    past 0.9 x its execution's fastest leg's speed x its limit (0.69 rad/s
    on the walks); and the runner's and the driver's gates pass every one."""
    from dataclasses import replace

    from jtc_model import peak_accel

    from box_opening.constants import (
        COMPLIANT_FREE_LINE_SPEED,
        COMPLIANT_JUNCTION_SPEED,
        COMPLIANT_QD_CEILING,
        FREE_LINE_SPEED,
        JOINT_VMAX,
    )
    from box_opening.primitives.core import _full_world
    from box_opening.runtime.legs import merge_groups
    from box_opening.runtime.retime import check_like_executor, retime_group
    from box_opening.runtime.runner import Runner, line_profile
    from box_opening.runtime.stamps import secs

    def as_flown(group, p, slow=False):
        # what Runner._run_motion sends for the execution `group` (one profile over it, through the fold its
        # legs mark, Leg.fold; a lone free-air line its own) and retime_group's report of it; its free-air lines
        # at FREE_LINE_SPEED where `slow`
        group = [
            replace(lg, speed=FREE_LINE_SPEED) if slow and lg.speed == COMPLIANT_FREE_LINE_SPEED else lg for lg in group
        ]
        if len(group) > 1:
            return retime_group(
                [lg.traj for lg in group], [lg.speed for lg in group], JOINT_VMAX, p, [lg.fold for lg in group]
            )
        traj = line_profile(group[0], p)
        return traj, {"duration_s": secs(traj.points[-1].time_from_start), "junction_speeds": [], "stops": 0}

    chain, cfg, home = trp._on_flatbot(ctx, monkeypatch)
    ctx.client.compliant = True  # as run_reach_press sets it: every leg below is a compliant run's
    button = (box[0], box[1], LID)
    ctx.cpose = rp.cpose_for_button(button, 0.0, ctx.model.button_offset)
    plan, why = rp.plan_reach(ctx, cfg, button, home, depth=True)
    assert why is None and plan.tilt_deg == 30
    way, why, _kind = rp.solve_way_in(ctx, cfg, button, plan.tilt_deg, plan.look_leg.goal_joints)
    assert way is not None, why
    q_held = _held_at_bottom(chain, way.stroke, LID, cfg)
    back, kind, why = rlo.way_back_legs(ctx, way, q_held)
    assert kind is None, why
    grip, why = rlo.solve_grip_way(
        ctx, cfg, button, plan.tilt_deg, back[-1].goal_joints, rlo.grip_lid_z(LID, dp._pads_z(chain, q_held))
    )
    assert grip is not None, why
    grip_in = rp.way_in_legs(ctx, cfg, grip)

    monkeypatch.setattr(rp, "_plan_motion", _plan_by_ik(chain, home))
    lift, why = rlo.plan_lift(ctx, cfg, grip_in[-1].goal_joints, grip.stroke.quat)
    assert lift is not None, why
    drop, _tier, _says = next(
        rlo.spot_candidates(ctx, _bare(monkeypatch, ctx), LID - 0.10, lift.legs[-1].goal_joints, seeds=(home,))
    )
    carry, why = rlo.plan_carry(ctx, cfg, lift.legs[-1].goal_joints, drop)
    assert carry is not None, why
    retreat, why = rlo.plan_home_after(ctx, cfg, carry)
    assert retreat is not None, why
    executions = {
        "way in": rp.way_in_legs(ctx, cfg, way),
        "way back": back,
        "grip in": grip_in,
        "back out": rlo._grip_backwards(ctx, grip, _full_world(ctx)),
        "lift": lift.legs,
        "retreat": retreat,
    }
    runner = Runner(ctx.client, log_dir=tmp_path)
    params = runner.retime_params()
    assert params.qd_ceiling == COMPLIANT_QD_CEILING and params.junction_cruise == COMPLIANT_JUNCTION_SPEED
    wrist = np.asarray(COMPLIANT_QD_CEILING[4:], float)
    timed = []
    for what, legs in executions.items():
        assert any(lg.speed == COMPLIANT_FREE_LINE_SPEED for lg in legs), (what, [lg.speed for lg in legs])
        plan_free = [lg for lg in legs if lg.plan_free]
        assert [(lg.name, runner._refusal(lg)) for lg in plan_free] == [(lg.name, None) for lg in plan_free], what
        timed += [(what, g) for g in merge_groups(legs) if any(lg.speed == COMPLIANT_FREE_LINE_SPEED for lg in g)]
    assert {what for what, _g in timed} == set(executions)
    for what, legs in timed:
        flown, info = as_flown(legs, params)
        was, before = as_flown(legs, replace(params, junction_cruise=None), slow=True)
        assert info["duration_s"] < before["duration_s"] and info["stops"] == before["stops"], (what, info, before)
        assert all(
            v <= 1.02 * b + 1e-9 for v, b in zip(info["junction_speeds"], before["junction_speeds"], strict=False)
        ), (what, info["junction_speeds"], before["junction_speeds"])
        assert peak_accel(flown)[0] <= max(1.1 * peak_accel(was)[0], 10.0), (what, peak_accel(flown), peak_accel(was))
        assert check_like_executor(flown, JOINT_VMAX) == [], what
        q = np.asarray([p.positions for p in flown.points])
        t = np.asarray([secs(p.time_from_start) for p in flown.points])
        # each interval's joint speed, what the ceilings bound (the stamps whole nanoseconds: 4e-8 of a 25 ms one);
        # the driver's quintic between two samples can run past it where the path turns, as it did at 0.3
        qd = np.abs(np.diff(q, axis=0)) / np.diff(t)[:, None]
        assert (qd[:, 4:] <= wrist * (1 + 1e-6)).all(), (what, qd[:, 4:].max(axis=0))
        arm = 0.9 * max(lg.speed for lg in legs) * np.asarray(JOINT_VMAX[:4], float)  # the planned home's: 1.0
        assert (qd[:, :4] <= arm * (1 + 1e-6)).all(), (what, qd[:, :4].max(axis=0))
        if what == "way in":
            k = next(i for i, lg in enumerate(legs) if lg.name in ("depth:approach", "depth:press"))
            assert info["junction_speeds"][k - 1] <= before["junction_speeds"][k - 1] + 1e-9, (info, before)


def test_the_lid_comes_down_faster_touches_the_table_gently_and_the_hand_turns_at_the_wrists_pace():
    """Owner 2026-10-29: "we also need to speed up the lid placement". The
    set-down's way down is free air and flies at the free-air speed (it was
    setdown_speed, 0.35), its touch at PLACE_TOUCH_SPEED, the press's own
    again (twice it set the lid down too hard, owner 2026-10-29 14:45);
    the hand's own turn (arm_joint_7), measured on 12:02's carry following
    0.45 rad/s 22 mrad behind, is capped at 0.9, the other wrist joints at
    0.45 as before."""
    from box_opening.constants import COMPLIANT_FREE_LINE_SPEED, COMPLIANT_QD_CEILING

    assert rlo.PLACE_TOUCH_SPEED == pytest.approx(dp.TOUCH_SPEED)
    assert COMPLIANT_FREE_LINE_SPEED > load_press_demo(PINK).setdown_speed
    assert COMPLIANT_QD_CEILING[4:] == (0.45, 0.45, 0.9)


def test_the_fingers_come_down_to_the_knob_opened_to_its_width_not_fully(ctx, monkeypatch, tmp_path):
    """2026-10-29 14:31:59: fully open (~85 mm), the fingertips came down
    46-49 mm from the knob's axis, on the rim of a lid only 52.5 mm in
    radius, and closed on it (0.147, "on the box"). The grip's way down
    opens them to the knob's width and GRIP_SIDE_CLEAR_M either side (64 mm
    for the pink canister's 44 mm knob: 32 mm off its axis, 20 mm inside the
    lid's edge); the release at the table still opens them fully."""
    from box_opening.constants import GRIPPER_CMD_CLOSED, GRIPPER_CMD_OPEN

    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 0
    m = ctx.model
    # 2026-11-12 19:12:49: open to the knob and 10 mm either side (64 mm), a finger came down at the edge of
    # a knob the press had aimed 7.5 mm off and the box was shut again. The pads now stand midway between
    # the knob's edge and the lid's: 74.5 mm for the 44 mm knob on the 105 mm lid
    width = 0.5 * (m.button_diameter_m + m.lid_dims[0])
    assert width == pytest.approx(0.0745) and width > m.button_diameter_m + 2 * rlo.GRIP_SIDE_CLEAR_M
    assert rec.legs["grip:open"].gripper_cmd == pytest.approx(rlo.grip_open_cmd(m))
    assert GRIPPER_CMD_OPEN < rlo.grip_open_cmd(m) < GRIPPER_CMD_CLOSED
    assert rlo.grip_open_cmd(m) == pytest.approx(GRIPPER_CMD_CLOSED * (1 - width / rlo.GRIPPER_OPEN_WIDTH_M))
    # the fingertips' place across the knob: as far inside the lid's edge as off the knob's, more than its aim was off
    lid_r = 0.5 * m.lid_dims[0]
    assert lid_r - width / 2 == pytest.approx(width / 2 - m.button_diameter_m / 2) and lid_r - width / 2 >= 0.015
    # a lid no wider than its knob and the clearance: the knob's width and GRIP_SIDE_CLEAR_M either side, as before
    small = SimpleNamespace(button_diameter_m=0.044, lid_dims=(0.050, 0.050, 0.02))
    assert rlo.grip_open_cmd(small) == pytest.approx(GRIPPER_CMD_CLOSED * (1 - 0.064 / rlo.GRIPPER_OPEN_WIDTH_M))
    assert rec.legs["place:open"].gripper_cmd == GRIPPER_CMD_OPEN  # the lid let go fully at the table


# ---- the grip's close-up record ----------------------------------------------------------


@pytest.mark.parametrize(
    "name, want",
    [
        ("wrist_grip_close_flatbot_20261030_1008_held.jpg", (345.5, 395.5, 48.5)),
        ("wrist_grip_close_flatbot_20261030_1059_air.jpg", (287.5, 389.5, 62.2)),
    ],
    ids=["10:08 held", "10:58 on air"],
)
def test_the_knobs_circle_is_found_in_the_grips_close_up(name, want):
    """2026-10-30's close-ups, the fingers open round the knob once the arm
    stood still (rebuilt at the wrist's 640 x 400 from the lid videos, the
    JPEG's): the knob's circle at the frame's bottom edge — 10:08's, held,
    centred at the edge; 10:58's second, on air, ~58 px to its left. A
    circle mostly past the edge is found to a few px (the held one's centre
    moved 6 px and its radius 7 between the video's frame and this JPEG):
    a record, not yet a correction."""
    import cv2

    img = cv2.imread(str(fixture_path(name)))
    got = rlo.grip_knob_circle(img)
    assert got is not None
    assert got[0] == pytest.approx(want[0], abs=3) and got[1] == pytest.approx(want[1], abs=3)
    assert got[2] == pytest.approx(want[2], abs=3)
    assert rlo.grip_knob_circle(np.full_like(img, 128)) is None  # no knob, no circle


def test_the_grips_close_up_is_kept_with_where_the_knob_sits_and_whether_it_held(monkeypatch):
    """Taken once the arm stands still before the close (Leg.when_still):
    the frame kept on a thread, the knob's circle measured on another, its
    place in the camera from its size (the button's 44 mm), noted with the
    grip's result."""
    import cv2

    from box_opening.tasks import press_demo

    img = cv2.imread(str(fixture_path("wrist_grip_close_flatbot_20261030_1059_air.jpg")))
    kept = []
    monkeypatch.setattr(press_demo, "_save_wrist_frame", lambda g, folder, caption, **kw: kept.append(folder) or folder)
    K = np.array([[398.4, 0.0, 338.0], [0.0, 398.3, 203.2], [0.0, 0.0, 1.0]])
    watcher = SimpleNamespace(grab=SimpleNamespace(color=img, k=K))
    shot = rlo._GripShot(watcher, SimpleNamespace(button_diameter_m=0.044), 2)
    notes = []
    runner = SimpleNamespace(note=lambda leg, **kw: notes.append((leg, kw)))
    shot.note(runner, 2, False, "grip 0.769 vs band [0.3, 0.55]")
    ((leg, row),) = notes
    assert leg == "grip_close_look" and row["attempt"] == 2 and row["held"] is False
    assert len(kept) == 1 and "wrist-grip-close-" in str(kept[0]) and str(kept[0]).endswith("-a2")
    u, v, r = row["knob_px"]
    z = 398.4 * 0.022 / r
    assert row["knob_cam_mm"] == pytest.approx(
        [1000 * z * (u - 338.0) / 398.4, 1000 * z * (v - 203.2) / 398.3, 1000 * z], abs=0.2
    )
    # no wrist frame: noted all the same, nothing kept
    notes.clear()
    rlo._GripShot(SimpleNamespace(), SimpleNamespace(button_diameter_m=0.044), 1).note(runner, 1, True, "grip 0.41")
    assert notes == [
        (
            "grip_close_look",
            dict(
                attempt=1,
                held=True,
                detail="grip 0.41",
                frame=None,
                knob_px=None,
                knob_cam_mm=None,
                why="no wrist frame",
            ),
        )
    ]


def test_each_grip_close_is_recorded_as_it_goes_out_nothing_waiting_for_it(ctx, monkeypatch, tmp_path):
    """The full run's close-up is taken as the close goes out (owner 2026-12-04: diagnostics, nothing stops for
    it; until then it rode the runner's wait for a still arm, Leg.when_still), and the record says which attempt
    and whether it held: here a close on air, then the grip once more that held."""
    shots = []
    real = rlo._GripShot

    def shot(watcher, model, attempt):
        shots.append((attempt, len(ctx.client.stills)))
        return real(watcher, model, attempt)

    monkeypatch.setattr(rlo, "_GripShot", shot)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)], knuckle=[AIR, KNOB_ON]
    )
    assert code == 0 and rec.legs["grip:close"].when_still is None and not rec.legs["grip:close"].send_when_still
    looks = [(r["attempt"], r["held"], r["why"]) for r in rows if r["leg"] == "grip_close_look"]
    assert looks == [(1, False, "no wrist frame"), (2, True, "no wrist frame")]
    # one shot a close, taken with no wait for the arm: the only waits are each watched way down's, before it
    stills = [r["before"] for r in rows if r["leg"] == "still"]
    assert [a for a, _n in shots] == [1, 2] and stills == ["grip:down", "grip:down"]


# ---- the grip straight from the press ---------------------------------------------------

FROM_PRESS = ["grip:rise", "grip:open"]  # the open sent under the rise once the pads leave the knob


def test_the_grip_straight_from_the_press_takes_the_lid_off_with_no_way_back_and_no_look(
    ctx, monkeypatch, tmp_path, capsys
):
    """Owner 2026-10-30: after the first press's hold the hand rises
    GRIP_RISE_M, the fingers opening to the knob's width as it does once the
    pads have left the knob (owner 2026-11-02: not on it), comes
    down the stroke's line to the grip's height — GRIP_LID_ABOVE_HELD_M
    over where the hold held the pads, less GRIP_BELOW_LID_M — and closes:
    no way back to the look pose, no look, no way down from it (10:08's
    were 2.6 + 0.7 + 3.2 s). The lift and the spot are planned while the
    hand rises; the fingers are open before it comes down; the way down
    is watched and hosts nothing, the carry and home planned before it with
    the arm at the rise's top; the rest as from the look pose."""
    from box_opening.tasks.press_contact import PadsAbove, PressContact

    order = []  # each goal sent (its stop_when, whether it hosted a plan) and the carry's plan, in turn
    real_execute, real_down = ctx.client.execute, rlo.grip_ahead_down
    monkeypatch.setattr(
        ctx.client,
        "execute",
        lambda *a, **k: (order.append((k.get("stop_when"), k.get("while_running") is not None)), real_execute(*a, **k))[
            1
        ],
    )
    monkeypatch.setattr(rlo, "grip_ahead_down", lambda first: (order.append("carry and home"), real_down(first))[1])
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], from_press=True)
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *FROM_PRESS,
        "grip:down",
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    runs = [names for names, _g in _executions(rec)]
    assert runs == [["reach:look"], WAY_IN, FROM_PRESS, ["grip:down"], CLOSE + CARRY, RELEASED, HOMED]
    planned = {name: at for name, at in rec.plans}
    # the lookahead split over the rise and its top (grip_ahead_rise, grip_ahead_down): the lift and the
    # first spot while the hand rose; the carry and home with the arm at the rise's top, after the rise's
    # goal, before the watched way down's — which hosts nothing — and nothing planned after it
    assert planned["lid:carry"] == planned["home"] == rec.events.index("grip:down")
    watch = rec.legs["grip:down"].stop_when
    assert isinstance(watch, PressContact)
    i = next(n for n, o in enumerate(order) if o != "carry and home" and o[0] is watch)
    assert order[i] == (watch, False) and order[i - 1] == "carry and home"
    assert order[i - 2][1] is True  # ... after the rise's goal, which hosted the lift and the first spot
    assert order.count("carry and home") == 1 and order[i + 1] != "carry and home"  # the close's lift, next
    (watched,) = (r for r in rows if r["leg"] == "grip_watch")
    assert (watched["attempt"], watched["from_press"], watched["met"], watched["settled"]) == (0, True, False, None)
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["chosen"] == "ahead, with the scene camera" and spot["spot_checks"] >= 1
    assert rec.legs["grip:open"].defer_join and rec.legs["grip:open"].gripper_cmd == pytest.approx(
        rlo.grip_open_cmd(ctx.model)
    )
    held = BUTTON[2] - 0.006  # the fake hold's pads
    opened = rec.legs["grip:open"]
    assert opened.send_with_previous_motion and isinstance(opened.send_when, PadsAbove)
    assert opened.send_when.z == pytest.approx(held + rlo.GRIP_OPEN_ABOVE_HELD_M)
    # the fake client keeps no feedback: the gate never said so, and the open went out at the rise's top
    (open_row,) = (r for r in rows if r["leg"] == "grip_open")
    assert open_row["under_rise"] is False and open_row["above_held_mm"] == pytest.approx(37.5)
    # the way down is watched for where the open fingertips meet the lid, and stops there (past 0)
    assert watch.cut is True and watch.past_m == 0.0 and watch.contact is None
    assert not [r for r in rows if r["leg"] == "grip_touch"]  # nothing met: the way down ended where it always did
    (grip,) = (r for r in rows if r["leg"] == "reach_grip")
    assert (grip["attempt"], grip["from_press"]) == (0, True)
    assert grip["lid_z"] == pytest.approx(held + rlo.GRIP_LID_ABOVE_HELD_M)
    assert grip["pads_z"] == pytest.approx(held + rlo.GRIP_LID_ABOVE_HELD_M - rlo.GRIP_BELOW_LID_M)
    assert not [r for r in rows if r["leg"] in ("reach_knob", "reach-after")]  # no look
    (result,) = (r for r in rows if r["leg"] == "reach_grip_result")
    assert result["ok"] is True and result["attempt"] == 0
    out = capsys.readouterr().out
    assert "GRIP STRAIGHT FROM THE PRESS" in out and out.rstrip().endswith("arm home")


def test_the_grip_from_the_press_comes_down_at_the_grips_speed_then_slowly_in_one_execution_watched_all_the_way(
    ctx, monkeypatch, tmp_path
):
    """Owner 2026-12-04 (implement all speed-ups; run 4 flew all 43 mm of it at TOUCH_SPEED): the grip straight
    from the press's way down split where its closed pads come down to GRIP_SLOW_OVER_LID_M over the knob's base
    (split_way_down) — 'grip:approach' at the grip's own speed to there, then 'grip:down' at TOUCH_SPEED — and
    flown as ONE execution from rest, the same watch on the whole of it: armed GRIP_TOUCH_ARM_M below where the
    descent starts, ending at the grip's end. A way down that starts at or below that height: all of it slow."""
    from box_opening.runtime import approach
    from box_opening.runtime.runner import Runner
    from box_opening.tasks.press_contact import pads_z

    class Chain:  # the pads at joint_2's value, give or take the tool's own reach
        def fk(self, q):
            return np.eye(3), np.array([0.5, 0.0, float(q[1])])

    chain = Chain()
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    cfg = load_press_demo(PINK)
    reach = pads_z(chain, [0.0] * 7)
    lid = 0.30
    down = [[0.0, z - reach, 0.0, 0.0, 0.0, 0.0, 0.0] for z in np.linspace(lid + 0.041, lid - 0.002, 44)]
    fast, slow = rlo.split_way_down(chain, down, lid + rlo.GRIP_SLOW_OVER_LID_M)
    assert fast[0] == down[0] and fast[-1] == slow[0] and slow[-1] == down[-1] and len(fast) + len(slow) == 45
    assert pads_z(chain, slow[0]) <= lid + rlo.GRIP_SLOW_OVER_LID_M < pads_z(chain, fast[-2])
    assert rlo.split_way_down(chain, slow, lid + rlo.GRIP_SLOW_OVER_LID_M) == (None, slow)  # starts there: all slow
    ctx.client.live = list(fast[0])
    runner = Runner(ctx.client, log_dir=tmp_path)
    res, touch = rlo.grip_down(
        ctx, runner, chain, slow, list(trp.DOWN_QUAT), rlo._full_world(ctx), 0, fast=(fast, cfg.grip_speed)
    )
    assert all(r.ok for r in res) and len(ctx.client.executed) == 1 and ctx.client.exec_starts == [fast[0]]
    assert ctx.client.stills == [0]  # from rest, as before
    assert touch.arm_z == pytest.approx(lid + 0.041 - rlo.GRIP_TOUCH_ARM_M) and touch.end_z == pytest.approx(
        lid - 0.002
    )
    rows = [json.loads(line) for f in sorted(tmp_path.glob("run-*.jsonl")) for line in open(f)]
    names = [r["leg"] for r in rows if r.get("kind") == "motion"]
    assert names == ["grip:approach", "grip:down"]  # one execution, a row each
    speeds = {r["leg"]: r["speed"] for r in rows if r.get("kind") == "motion"}
    assert speeds == {"grip:approach": cfg.grip_speed, "grip:down": dp.TOUCH_SPEED}
    (watched,) = (r for r in rows if r["leg"] == "grip_watch")
    assert watched["fast_mm"] == pytest.approx(1000 * (lid + 0.041 - pads_z(chain, slow[0])), abs=0.1)


def test_the_grip_from_the_press_is_up_and_down_the_strokes_line(ctx, monkeypatch):
    """grip_from_hold_lines: up GRIP_RISE_M from the hold onto the stroke's
    line, under the exit's looser gate (EXIT_MAX_STEP_RAD), then down it to
    the pads GRIP_LID_ABOVE_HELD_M - GRIP_BELOW_LID_M over where they were
    held under the line's own (MAX_STEP_RAD), the stroke's attitude."""
    from box_opening.runtime.kinematics import EXIT_MAX_STEP_RAD

    asked, gates = [], []

    class Chain:
        def fk(self, q):
            return np.eye(3), np.array([0.6 + q[0], -0.2 + q[1], 0.30 + q[2]])

        def straight_line(self, q0, xyz, quat, max_step_rad=None):
            asked.append((list(xyz), list(quat)))
            gates.append(max_step_rad)
            return [list(q0), [xyz[0] - 0.6, xyz[1] + 0.2, xyz[2] - 0.30] + [0.0] * 4], None

    from box_opening.runtime import approach

    monkeypatch.setattr(approach, "_chain", lambda: Chain())
    monkeypatch.setattr(dp, "line_refusal", lambda chain, pts: None)
    way = SimpleNamespace(stroke=SimpleNamespace(q0=[0.004, -0.003, 0.05, 0, 0, 0, 0], quat=[0, 1, 0, 0]))
    rise, down, why = rlo.grip_from_hold_lines(ctx, way, [0.0, 0.0, 0.0, 0, 0, 0, 0])  # held, 4-3 mm off the line
    assert why is None
    (top, q_top), (bottom, q_bottom) = asked
    assert top == pytest.approx([0.604, -0.203, 0.30 + rlo.GRIP_RISE_M])
    assert bottom == pytest.approx([0.604, -0.203, 0.30 + rlo.GRIP_LID_ABOVE_HELD_M - rlo.GRIP_BELOW_LID_M])
    assert q_top == q_bottom == [0, 1, 0, 0] and rise[0] == [0.0] * 7 and down[0] == rise[-1]
    assert gates == [EXIT_MAX_STEP_RAD, None]  # None: the way down to the knob is asked under MAX_STEP_RAD


def test_the_rise_off_the_hold_clears_a_popped_knob_on_a_risen_lid_and_leans_where_straight_does_not_fly(
    ctx, monkeypatch
):
    """Flatbot 2026-11-12 19:12:49 (the owner: "it just didnt raise high enough before it came back down to
    grab it, reclosing the box"): the rise was 25 mm, the pads got 22.9 mm up, and a popped knob's top stands
    ~25 mm over the hold (the stroke, the released lid's rise, the knob over it). The rise is the stroke, the
    most a released lid rises and a knob's height; where that line does not fly, the same with the hand
    leaning further back by its top and back to the stroke's attitude on the way down, then
    GRIP_RISE_MIN_M each way; where none flies, the first refusal."""
    assert rlo.GRIP_RISE_M == pytest.approx(rlo.KNOB_STROKE_M + rlo.LID_POP_M[1] + rlo.KNOB_STROKE_M)
    assert rlo.GRIP_RISE_M >= 0.040 > rlo.GRIP_RISE_MIN_M > rlo.GRIP_RISE_LEAST_M > 0.025
    assert rlo.GRIP_OPEN_ABOVE_HELD_M > 0.025  # the fingers spread over the popped knob's top, not on it
    lines, walks = [], []

    class Chain:
        def __init__(self, straight):
            self.straight = straight

        def fk(self, q):
            return np.eye(3), np.array([0.6 + q[0], -0.2 + q[1], 0.30 + q[2]])

        def straight_line(self, q0, xyz, quat, max_step_rad=None):
            lines.append(round(xyz[2] - 0.30, 4))
            if not self.straight(xyz[2] - 0.30):
                return None, "the chair and user: arm_half_arm_1_link 0 mm into person/lap"
            return [list(q0), [xyz[0] - 0.6, xyz[1] + 0.2, xyz[2] - 0.30] + [0.0] * 4], None

        def walk(self, q0, xyz, quat, step_m=None, max_step_rad=None):
            walks.append((round(xyz[2] - 0.30, 4), [round(v, 4) for v in quat]))
            return [list(q0), [xyz[0] - 0.6, xyz[1] + 0.2, xyz[2] - 0.30] + [0.0] * 4], None

    from box_opening.geometry import rotate_about_world_axis
    from box_opening.runtime import approach

    monkeypatch.setattr(dp, "line_refusal", lambda chain, pts: None)
    way = SimpleNamespace(stroke=SimpleNamespace(q0=[0.0, 0.0, 0.05, 0, 0, 0, 0], quat=[0.0, 1.0, 0.0, 0.0]))
    held = [0.0] * 7
    low = rlo.GRIP_LID_ABOVE_HELD_M - rlo.GRIP_BELOW_LID_M
    # straight up flies: the full rise, no lean asked
    monkeypatch.setattr(approach, "_chain", lambda: Chain(lambda dz: True))
    rise, down, why = rlo.grip_from_hold_lines(ctx, way, held)
    assert why is None and lines == [pytest.approx(rlo.GRIP_RISE_M), pytest.approx(low)] and walks == []
    # no straight line up: the full rise leaning the least, and back to the stroke's attitude coming down
    lines.clear()
    monkeypatch.setattr(approach, "_chain", lambda: Chain(lambda dz: False))
    rise, down, why = rlo.grip_from_hold_lines(ctx, way, held)
    leaned = rotate_about_world_axis(
        way.stroke.quat,
        (-0.2 / math.hypot(0.6, 0.2), -0.6 / math.hypot(0.6, 0.2), 0.0),
        math.radians(rlo.LIFT_LEAN_DEG[0]),
    )
    assert why is None and lines == [pytest.approx(rlo.GRIP_RISE_M)]
    assert walks == [
        (pytest.approx(rlo.GRIP_RISE_M), [pytest.approx(v, abs=1e-4) for v in leaned]),
        (pytest.approx(low), [0.0, 1.0, 0.0, 0.0]),
    ]
    assert rise[-1][2] == pytest.approx(rlo.GRIP_RISE_M) and down[0] == rise[-1] and down[-1][2] == pytest.approx(low)
    # nothing flies: the first refusal, the full straight rise's
    Chain.walk = lambda self, q0, xyz, quat, step_m=None, max_step_rad=None: (None, "IK did not converge")
    rise, down, why = rlo.grip_from_hold_lines(ctx, way, held)
    assert rise is None and down is None and why.startswith("the rise off the button (the chair and user")


def test_a_leaning_grip_comes_down_further_out_so_the_pads_low_half_takes_the_knob(ctx, monkeypatch):
    """A hand leaning back toward the arm holds its pads' ends on a slant (fingers.pad_corner_below_m): with
    their middle over the knob the corner nearest the arm meets the lid first and the pads take the knob's
    side that much higher — 2.8 mm at 15 deg, 4.6 at 25, 5.5 at 30, of a knob 7.8 mm proud. grip_shift_m puts
    the pads' middle that far out past the knob's centre that their ends over it stand no more than
    GRIP_PAD_OVER_M over the corner, and never nearer their edge than GRIP_PAD_EDGE_M; a hand nearly
    straight down is not shifted. The grip straight from the press ends its way down there, on the stroke's
    line where that does not fly; the grip from the look pose comes down to a point that far further out."""
    from box_opening.runtime import approach, fingers

    half = 0.5 * fingers.PAD_WIDTH_M
    assert fingers.pad_corner_below_m(15.0) == pytest.approx(0.0028, abs=1e-4)
    assert (
        fingers.pad_corner_below_m(30.0) == pytest.approx(0.0055, abs=1e-4) and fingers.pad_corner_below_m(0.0) == 0.0
    )
    model = ContainerModel.load(PINK)
    at = (0.6, -0.2)

    def shift(lean):
        return rlo.grip_shift_m(rp.reach_quat(model, at, lean))

    assert shift(0.0) == 0.0 and shift(10.0) == 0.0
    assert shift(15.0) == pytest.approx(half - rlo.GRIP_PAD_OVER_M / math.sin(math.radians(15.0)), abs=2e-4)
    assert 0.003 < shift(15.0) < shift(20.0) < shift(25.0) < shift(30.0) <= half - rlo.GRIP_PAD_EDGE_M
    assert shift(60.0) == pytest.approx(half - rlo.GRIP_PAD_EDGE_M)
    # the grip straight from the press: the way down ends that far out from the arm, past the stroke's line
    lines = []

    class Chain:
        refuse_out = False

        def fk(self, q):
            return np.eye(3), np.array([at[0] + q[0], at[1] + q[1], 0.30 + q[2]])

        def straight_line(self, q0, xyz, quat, max_step_rad=None):
            lines.append([round(float(v), 5) for v in xyz])
            if self.refuse_out and math.hypot(xyz[0], xyz[1]) > math.hypot(*at) + 1e-4:
                return None, "IK did not converge 80% of the way"
            return [list(q0), [xyz[0] - at[0], xyz[1] - at[1], xyz[2] - 0.30] + [0.0] * 4], None

        def walk(self, q0, xyz, quat, step_m=None, max_step_rad=None):
            return None, "no walk"

    chain = Chain()
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    monkeypatch.setattr(dp, "line_refusal", lambda chain_, pts: None)
    quat = rp.reach_quat(model, at, 25.0)
    way = SimpleNamespace(stroke=SimpleNamespace(q0=[0.0, 0.0, 0.05, 0, 0, 0, 0], quat=quat))
    rise, down, why = rlo.grip_from_hold_lines(ctx, way, [0.0] * 7)
    out = rlo.grip_shift_m(quat)
    d = math.hypot(*at)
    assert why is None and lines[0][:2] == pytest.approx(list(at))  # the rise: straight up the stroke's line
    assert lines[1][:2] == pytest.approx([at[0] * (1 + out / d), at[1] * (1 + out / d)], abs=1e-5)
    assert math.hypot(lines[1][0] - at[0], lines[1][1] - at[1]) == pytest.approx(out, abs=1e-5)
    # where no way down ends out there, the stroke's own line, as a hand straight down comes down
    lines.clear()
    chain.refuse_out = True
    rise, down, why = rlo.grip_from_hold_lines(ctx, way, [0.0] * 7)
    assert why is None and lines[-1][:2] == pytest.approx(list(at)) and len(lines) > 2
    # the grip from the look pose: solved for the knob, then for the point further out, which is the one flown
    asked = []
    leaning = SimpleNamespace(pts=[[0.0] * 7], quat=quat, walked=True, slide=None, short_deg=25.0)
    monkeypatch.setattr(
        rp,
        "reach_from_here",
        lambda ctx_, cfg_, button, tilt, need_stroke=True, q=None: (
            asked.append(tuple(button)),
            ([], SimpleNamespace(slide_pts=[[0.0] * 7], start_xyz=[0, 0, 0], quat=quat), None),
        )[1],
    )
    monkeypatch.setattr(rp, "walk_or_turn", lambda *a, **k: (leaning, None))
    monkeypatch.setattr(rlo, "grip_descent", lambda *a, **k: (SimpleNamespace(legs=[]), None))
    cfg = load_press_demo(PINK)
    got, why = rlo.solve_grip_way(ctx, cfg, (at[0], at[1], 0.36), 30, [0.0] * 7, 0.36)
    assert why is None and len(asked) == 2 and asked[0] == pytest.approx((at[0], at[1], 0.36))
    assert asked[1] == pytest.approx((at[0] * (1 + out / d), at[1] * (1 + out / d), 0.36), abs=1e-6)
    assert got.plan.slide_pts == [[0.0] * 7]


def test_open_fingertips_stand_above_shut_ones_by_the_2f85s_linkage_and_the_touch_rise_follows():
    """fingers.pads_above_shut, from flatbot's URDF: 13.5 mm fully open, 2.3 mm on the 44 mm knob (0.41 rad),
    nothing shut. touch_rise_m: once the open fingertips have met the lid the hand comes back up what closing
    onto the knob brings the pads out, and GRIP_TOUCH_CLEAR_M, so they close round the knob's base."""
    from box_opening.runtime import fingers

    assert fingers.pads_above_shut(0.0) == pytest.approx(0.0135, abs=3e-4)
    assert fingers.pads_above_shut(0.41) == pytest.approx(0.0023, abs=3e-4)
    assert fingers.pads_above_shut(0.8) == 0.0 and fingers.pads_above_shut(1.5) == 0.0
    model = ContainerModel.load(PINK)
    open_h = fingers.pads_above_shut(rlo.grip_open_cmd(model))
    knob_h = fingers.pads_above_shut(rlo._width_cmd(model.button_diameter_m))
    assert 0.008 < open_h < 0.012 and 0.002 < knob_h < 0.004
    assert rlo.touch_rise_m(model) == pytest.approx(open_h - knob_h + rlo.GRIP_TOUCH_CLEAR_M)


def test_fingertips_that_meet_the_lid_on_the_way_down_stop_there_and_close_round_the_knobs_base(
    ctx, monkeypatch, tmp_path, capsys
):
    """The way down to the knob ends where the open fingertips meet something — a released lid stands
    ~10 mm higher than the hold says, and pressed on down it shut the box again (2026-11-12 19:12:49). The
    hand comes back up touch_rise_m (grip:settle) and the fingers close there; the lift planned ahead from
    the way down's planned end, lower, is not flown: the close plans its own from where the hand stands,
    the carry chosen after it."""
    from box_opening.tasks import press_contact

    class Met(press_contact.PressContact):
        def __call__(self, progress):
            if self.final:  # the set-down's own watch: as it is
                return super().__call__(progress)
            self.contact, self.how = (0.4, BUTTON[2] + 0.011, 0.004), "fast"  # the pads' height where they met
            self.detected_t = 0.45
            return False  # the fake client flies the leg to its end: the stop itself is the real client's

    monkeypatch.setattr(press_contact, "PressContact", Met)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], from_press=True)
    assert code == 0
    i = rec.events.index("grip:down")
    assert rec.events[i : i + 5] == ["grip:down", "grip:settle", "grip:close", "lid:lift", "lid:clear"]
    runs = [names for names, _g in _executions(rec)]
    assert (
        ["grip:settle"] in runs and LIFTED in runs and CLEAR in runs and CLEAR + CARRY not in runs
    )  # the lift from where it stands
    (met,) = (r for r in rows if r["leg"] == "grip_touch")
    held = BUTTON[2] - 0.006
    assert met["how"] == "fast" and met["over_held_mm"] == pytest.approx(1000 * (BUTTON[2] + 0.011 - held), abs=0.1)
    assert met["rise_mm"] == pytest.approx(1000 * rlo.touch_rise_m(ctx.model), abs=0.1)
    assert "the open fingertips met the lid" in capsys.readouterr().out


def _meets(ctx, monkeypatch, above):
    """Each grip's watched way down (grip_down) meeting something `above` in turn — how far over its planned
    end (m), None: nothing — and cut there: the watch says so at its first poll and the fake client ends that
    goal "stopped", as the real one does once the reference reaches the cut. The set-down's watches as they
    are. Returns the watches made, in order. (2026-12-07: _full_flow polls a stop_when at the motion's first
    sample too since 0ff866c, as the real client does; a real grip watch is armed GRIP_TOUCH_ARM_M below where
    the descent starts and meets nothing there, so neither does this one: it meets at its first poll after.)"""
    from box_opening.tasks import press_contact

    made, left = [], list(above)

    class Met(press_contact.PressContact):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            if not self.final:
                made.append(self)
                self.meet = left.pop(0) if left else None

        def __call__(self, progress):
            if self.final or self.meet is None:
                return super().__call__(progress)
            if progress <= 0.0:
                return False  # (not yet armed: the descent's first sample)
            if self.contact is None:
                self.contact, self.how, self.detected_t = (0.4, self.end_z + self.meet, 0.004), "fast", 0.45
                self.stop_z, self.f_stop, self.stopped_frac = self.contact[1], progress, progress
                ctx.client.exec_script.insert(0, ("stopped", {"message": "stopped part-way", "progress": progress}))
            return True

    monkeypatch.setattr(press_contact, "PressContact", Met)
    return made


def _goals(ctx, monkeypatch):
    """Every goal the fake client is sent, in turn: (its stop_when, whether it hosts a plan, its first and its
    last joints)."""
    sent, real = [], ctx.client.execute

    def execute(traj, speed, **kw):
        pts = [list(p.positions) for p in traj.points]
        sent.append((kw.get("stop_when"), kw.get("while_running") is not None, pts[0], pts[-1]))
        return real(traj, speed, **kw)

    monkeypatch.setattr(ctx.client, "execute", execute)
    return sent


def test_a_pad_met_on_the_way_down_from_the_press_is_cut_and_settled_before_anything_is_planned(
    ctx, monkeypatch, tmp_path
):
    """The grip straight from the press, the pads stalled 10 mm above the way down's end: the reference is cut
    there, the very next goal is grip:settle (nothing planned between, nothing hosted), the fingers close and
    the band judges. The carry planned ahead at the rise's top, from the planned end, is dropped: the lift
    goes from where the hand stands, the carry after it."""
    made = _meets(ctx, monkeypatch, [0.010])
    sent = _goals(ctx, monkeypatch)
    finishes = []
    real_down = rlo.grip_ahead_down
    monkeypatch.setattr(rlo, "grip_ahead_down", lambda first: (finishes.append(1), real_down(first))[1])
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], from_press=True)
    assert code == 0
    (watch,) = made
    i = next(n for n, s in enumerate(sent) if s[0] is watch)
    assert sent[i][1] is False  # the watched way down hosts nothing
    assert sent[i + 1][0] is None and sent[i + 1][1] is False  # ... and the next goal is the settle, hosting nothing
    assert sent[i + 1][2] == pytest.approx(sent[i][3])  # from where the arm stands
    d = rec.events.index("grip:down")
    assert rec.events[d : d + 3] == ["grip:down", "grip:settle", "grip:close"]
    assert not [name for name, at in rec.plans if at == d + 1]  # nothing planned while it was cut and settled
    assert finishes == [1]  # the carry and home ahead, planned at the rise's top: from the planned end ...
    runs = [names for names, _g in _executions(rec)]
    assert (
        ["grip:down"] in runs
        and ["grip:settle"] in runs
        and LIFTED in runs
        and CLEAR in runs
        and CLEAR + CARRY not in runs
    )
    assert rec.legs["lid:lift"].traj.points[0].positions == pytest.approx(sent[i + 1][3])  # ... dropped
    (touch,) = (r for r in rows if r["leg"] == "grip_touch")
    assert (touch["attempt"], touch["from_press"], touch["settled"]) == (0, True, True)
    assert touch["above_end_mm"] == pytest.approx(10.0, abs=0.05)
    (watched,) = (r for r in rows if r["leg"] == "grip_watch")
    assert watched["met"] is True and watched["settled"] is True and watched["contact"]["cut"] is True
    (result,) = (r for r in rows if r["leg"] == "reach_grip_result")
    assert result["ok"] is True  # the band judged the close: the knob


def test_a_grip_from_the_press_cut_above_its_end_that_closes_on_air_goes_back_from_where_the_arm_stands(
    ctx, monkeypatch, tmp_path
):
    """The grip straight from the press, the open fingertips meeting something 10 mm above the way down's
    end: cut there, settled up, and the fingers close on air. The way back to the look pose starts where the
    settle left the arm, above the way down's planned end: one planned from that end would first take the
    open hand back down onto what it met. From the look pose the grip takes the knob."""
    made = _meets(ctx, monkeypatch, [0.010])
    sent = _goals(ctx, monkeypatch)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], knuckle=[AIR, KNOB_ON], from_press=True
    )
    assert code == 0
    i = next(n for n, s in enumerate(sent) if s[0] is made[0])  # the grip's watched way down, cut
    planned_end, settled = sent[i][3], sent[i + 1][3]  # where it was planned to end; where the settle left the arm
    assert settled != pytest.approx(planned_end)
    d = rec.events.index("grip:down")
    assert rec.events[d : d + 3] == ["grip:down", "grip:settle", "grip:close"]
    missed = [r for r in rows if r["leg"] == "reach_grip_result"][0]
    assert missed["ok"] is False and missed["on_air"] is True and missed["from_press"] is True
    assert sent[i + 2][2] == pytest.approx(settled)  # the next goal, the way back: from where the arm stands ...
    assert rec.legs["depth:rise"].traj.points[0].positions == pytest.approx(settled)  # ... up the press's stroke
    assert rec.events.index("depth:rise") > rec.events.index("grip:close")


@pytest.mark.parametrize("from_press", [True, False], ids=["straight from the press", "from the look pose"])
def test_a_settle_up_off_the_touch_stopped_part_way_stops_the_run_and_the_fingers_never_close(
    ctx, monkeypatch, tmp_path, capsys, from_press
):
    """The open fingertips met the lid 10 mm over the way down's end and the hand went back up off it
    (grip:settle), and the driver stopped that part way: the arm stands somewhere between, its spring
    pulling on toward the line's next point. That is no "no way up off the touch" (where the fingers close
    where the hand stands): the run STOPs as for a way down stopped part way, the springs let go once,
    and nothing closes or lifts (review of 2026-12-02: the close and the lift went on from it)."""
    made = _meets(ctx, monkeypatch, [0.010])
    real, stopped = ctx.client.execute, []

    def execute(traj, speed, **kw):
        if made and made[0].contact is not None and kw.get("stop_when") is None and not stopped:
            stopped.append(len(ctx.client.executed) + 1)  # the goal after the cut way down: the settle
            ctx.client.exec_script.insert(0, (trp.STOPPED[0], dict(trp.STOPPED[1])))
        return real(traj, speed, **kw)

    monkeypatch.setattr(ctx.client, "execute", execute)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], from_press=from_press)
    assert code == 1 and rec.events[-1] == "grip:settle" and "grip:close" not in rec.events
    assert ctx.client.lets_go == stopped == [len(ctx.client.executed)]  # let go once, after the settle
    (touch,) = (r for r in rows if r["leg"] == "grip_touch")
    assert touch["settled"] is False and touch["stopped"] is True
    assert not [r for r in rows if r["leg"] == "reach_grip_result"]
    out = capsys.readouterr().out
    assert "the way up off the touch stopped part way (" in out and "the fingers close where the hand stands" not in out
    assert "STOP: the way down to the knob stopped " + ("(" if from_press else "during grip:settle (") in out


def test_fingers_that_did_not_open_on_the_way_in_to_the_knob_back_out_before_the_hand_comes_down(
    ctx, monkeypatch, tmp_path, capsys
):
    """The grip from the look pose: the fingers open to the knob's width as the way in flies (deferred, joined
    after it). Joined only at the close, an open that failed sent the press's shut fingers down onto the popped
    knob (grip:down). It is joined at the top of grip:down, as the grip straight from the press joins its own
    before the hand comes down (_grip_from_hold): not open, the hand backs out the way it came, nothing touched,
    and goes home (review of 2026-12-02)."""
    real, failed = ctx.client.gripper_join, []

    def join(handle):
        if not failed and float(handle[1]) == pytest.approx(rlo.grip_open_cmd(ctx.model)):
            failed.append(len(ctx.client.executed))
            return False, AIR, False
        return real(handle)

    monkeypatch.setattr(ctx.client, "gripper_join", join)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 1 and len(failed) == 1
    assert "grip:down" not in rec.events and "grip:close" not in rec.events
    assert rec.events[-1] == "home" and ctx.client.lets_go == []  # backed out and home: nothing to let go
    assert not [r for r in rows if r["leg"] in ("grip_watch", "reach_grip_result")]
    out = capsys.readouterr().out
    assert (
        "the fingers did not open over the knob (gripper at %.3f (overlapped)) — the lid is not taken off" % AIR in out
    )
    assert "backing out the way the hand came down" in out


def test_the_grip_from_the_look_pose_flies_its_last_stretch_on_its_own_to_the_same_joints(monkeypatch, tmp_path):
    """The grip from the look pose, nothing met: the same legs to the same joints as before it was watched,
    flown as two goals split at the top of grip:down — the way in hosting the lift, the spot, the carry and
    home, planned from where grip:down ends; the arm at rest (noted 'still'); then grip:down, watched, hosting
    nothing — and the close, the lift and the set-down as one goal, as before."""
    from conftest import CFG, LID_SPOT, FakeClient, FakeStore

    from box_opening.primitives.core import Ctx

    flown = {}
    for touch in (False, True):
        monkeypatch.setattr(rlo, "GRIP_TOUCH", touch)
        here = Ctx(  # the `ctx` fixture's, afresh for each run
            model=ContainerModel.load(CFG),
            cpose=ContainerPose(xyz=(0.45, 0.0, -0.07), yaw=0.0),
            client=FakeClient(),
            worlds=FakeStore(),
            config_path=CFG,
            lid_drop=LID_SPOT,
        )
        sent = _goals(here, monkeypatch)
        (tmp_path / str(touch)).mkdir()
        code, rec, _chain, rows = _full_flow(here, monkeypatch, tmp_path / str(touch), [(BUTTON, 0.4), (UP, 9.0)])
        assert code == 0
        flown[touch] = (rec, sent, rows)
    (off, sent_off, _rows), (on, sent_on, rows) = flown[False], flown[True]
    assert on.events == off.events
    for name in GRIP[1:]:
        assert on.legs[name].goal_joints == pytest.approx(off.legs[name].goal_joints), name
        assert [v for p in on.legs[name].traj.points for v in p.positions] == pytest.approx(
            [v for p in off.legs[name].traj.points for v in p.positions]
        ), name
    runs_off, runs_on = [n for n, _g in _executions(off)], [n for n, _g in _executions(on)]
    assert GRIP in runs_off and GRIP not in runs_on and GRIP[:-1] in runs_on and ["grip:down"] in runs_on
    assert CLOSE + CARRY in runs_off and CLOSE + CARRY in runs_on
    assert len(sent_on) == len(sent_off) + 1  # one more goal: the last stretch's own
    watch = on.legs["grip:down"].stop_when
    i = next(n for n, s in enumerate(sent_on) if s[0] is watch)
    assert sent_on[i][1] is False and sent_on[i - 1][1] is True  # the way in hosted the plans, the stretch none
    assert sent_on[i][2] == pytest.approx(sent_on[i - 1][3])  # from where the way in stopped
    # the plans hosted by the way in: from where grip:down ends, as before from where the one goal ended
    lift_on, lift_off = on.legs["lid:lift"].traj.points[0].positions, off.legs["lid:lift"].traj.points[0].positions
    assert list(lift_on) == pytest.approx(list(lift_off))
    assert list(lift_off) == pytest.approx(list(off.legs["grip:down"].goal_joints))
    legs = [r["leg"] for r in rows]
    assert [r["before"] for r in rows if r["leg"] == "still"][0] == "grip:down"
    (watched,) = (r for r in rows if r["leg"] == "grip_watch")
    assert (watched["attempt"], watched["from_press"], watched["met"]) == (1, False, False)
    assert legs.index("grip_watch") < legs.index("reach_grip_result")
    assert off.legs["grip:down"].stop_when is None


def test_a_look_pose_grip_cut_above_its_end_backs_out_and_lifts_from_where_the_arm_stands(ctx, monkeypatch, tmp_path):
    """The grip from the look pose, a pad stalled 12 mm above the end: cut, settle, the close on air, the
    second try as before (re-aimed, 10 mm lower), its way back up solved from where the arm stood, not from
    the planned end. The second try meets the lid 8 mm above its own end: cut, settle, the close on the knob,
    and the lift starts from the arm's own joints."""
    made = _meets(ctx, monkeypatch, [0.012, 0.008])
    sent = _goals(ctx, monkeypatch)
    again = (UP[0] + 0.004, UP[1], UP[2])
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0), (again, 9.0)], knuckle=[AIR, KNOB_ON]
    )
    assert code == 0
    first, second = made
    a = next(n for n, s in enumerate(sent) if s[0] is first)
    b = next(n for n, s in enumerate(sent) if s[0] is second)
    settled_1, settled_2 = sent[a + 1][3], sent[b + 1][3]  # where each settle left the arm
    assert sent[a + 1][0] is None and sent[b + 1][0] is None  # each cut, then at once the settle
    # the way back after the close on air: up from where the settle left the arm, not from where grip:down
    # was planned to end (the fake rise_back_up: from the arm's joints to the stroke's start)
    assert sent[a + 2][2] == pytest.approx(settled_1) and sent[a + 2][2] != pytest.approx(sent[a][3])
    assert rec.legs["grip:up"].traj.points[0].positions == pytest.approx(settled_1)
    # the second try: re-aimed, 10 mm lower; its lift from where its settle left the arm
    grips = [r for r in rows if r["leg"] == "reach_grip"]
    assert [g["attempt"] for g in grips] == [1, 2]
    assert grips[1]["lid_z"] == pytest.approx(grips[0]["lid_z"] - rlo.GRIP_RETRY_LOWER_M)
    assert rec.legs["lid:lift"].traj.points[0].positions == pytest.approx(settled_2)
    touches = [r for r in rows if r["leg"] == "grip_touch"]
    assert [(t["attempt"], t["from_press"]) for t in touches] == [(1, False), (2, False)]
    assert [t["above_end_mm"] for t in touches] == [pytest.approx(12.0, abs=0.05), pytest.approx(8.0, abs=0.05)]
    results = [(r["attempt"], r["ok"]) for r in rows if r["leg"] == "reach_grip_result"]
    assert results == [(1, False), (2, True)]


def test_a_look_pose_grip_cut_on_air_twice_backs_out_the_second_time_from_where_the_arm_stands(
    ctx, monkeypatch, tmp_path
):
    """Both tries cut above their ends and closed on air: the last way back up, before home, is solved
    from where the second settle left the arm, as the first was."""
    made = _meets(ctx, monkeypatch, [0.012, 0.008])
    sent = _goals(ctx, monkeypatch)
    aims = [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0), (REGRIP, 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, knuckle=AIR)
    assert code == 1
    _first, second = made
    b = next(n for n, s in enumerate(sent) if s[0] is second)
    settled = sent[b + 1][3]
    assert sent[b + 2][2] == pytest.approx(settled) and sent[b + 2][2] != pytest.approx(sent[b][3])
    assert rec.legs["grip:up"].traj.points[0].positions == pytest.approx(settled)
    assert rec.events[-1] == "home"
    results = [(r["attempt"], r["ok"]) for r in rows if r["leg"] == "reach_grip_result"]
    assert results == [(1, False), (2, False)]


def test_a_look_pose_grip_cut_with_no_lift_off_the_box_backs_out_from_where_the_arm_stands(ctx, monkeypatch, tmp_path):
    """Cut above its end, and no lift plans from where the arm stands: nothing closes, and the way back up
    is solved from where the settle left the arm."""
    made = _meets(ctx, monkeypatch, [0.012])
    sent = _goals(ctx, monkeypatch)
    monkeypatch.setattr(rlo, "plan_lift", lambda *a, **k: (None, "no lift"))
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code != 0 and "grip:close" not in rec.events
    (watch,) = made
    a = next(n for n, s in enumerate(sent) if s[0] is watch)
    settled = sent[a + 1][3]
    assert sent[a + 2][2] == pytest.approx(settled) and sent[a + 2][2] != pytest.approx(sent[a][3])
    assert rec.legs["grip:up"].traj.points[0].positions == pytest.approx(settled)


def _pushed_at_the_close(ctx, monkeypatch, by=0.05):
    """The arm stands `by` rad (joint 4) off where the way down was planned to end as the first close
    goes out: a way down that stopped short with no contact felt, or the close pulling the hand. Returns
    the joints it stands at then."""
    from box_opening.runtime.runner import Runner

    real, at = Runner._run_gripper, []

    def close(self, leg):  # as the close goes out (no wait for a still arm before it since 2026-12-04)
        if leg.name == "grip:close" and not at:
            ctx.client.live[3] += by
            at.append(list(ctx.client.live))
        return real(self, leg)

    monkeypatch.setattr(Runner, "_run_gripper", close)
    return at


def test_a_lift_planned_ahead_that_no_longer_starts_where_the_arm_stands_after_the_close_is_planned_from_there(
    ctx, monkeypatch, tmp_path, capsys
):
    """The watched way down met nothing, and the arm stands 0.05 rad from its planned end after the close:
    the lift planned ahead from that end is refused by the runner's drift gate. The knob held, the lift is
    planned from where the arm stands, as after a contact, and flies alone; the spot is looked for after it,
    and the run goes on to the set-down and home."""
    at = _pushed_at_the_close(ctx, monkeypatch)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 0
    closed = rec.events.index("grip:close")
    assert rec.events[closed:] == [*CLOSE, *CARRY, "lid:lift", "lid:clear", "spot-stop", *CARRY, *HOME]
    assert rec.legs["lid:lift"].traj.points[0].positions == pytest.approx(at[0])  # from where the arm stands
    assert rec.events.count("grip:close") == 1  # closed once: the knob still held
    assert [r["ok"] for r in rows if r["leg"] == "reach_grip_result"] == [True]
    assert "the lift does not start where the arm stands after the close" in capsys.readouterr().out


@pytest.mark.parametrize("top", [AIR, 0.70], ids=["shut on nothing", "stopped short of shut"])
def test_a_lid_that_slips_out_on_a_lift_planned_again_after_the_close_is_read_at_its_top_and_gripped_again(
    ctx, monkeypatch, tmp_path, top
):
    """The lift planned ahead refused after the close (the arm 0.05 rad off where it was planned from), and
    planned again from where the arm stands: that lift too flies alone and the fingers are read at its top.
    The lid slipped out there: nothing after the lift flies; the hand backs out from the top of that lift,
    the fingers opened first only where they stopped short of shut; the wrist aims again and the second
    grip takes the lid off. The first grip is never recorded held."""
    _pushed_at_the_close(ctx, monkeypatch)
    kept = _backed_out_from(monkeypatch)
    aims = [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, top=[top, None])
    assert code == 0
    closed = rec.events.index("grip:close")
    opened = ["grip:open"] if top < AIR else []
    # the one motion from the close refused at the lift, then the lift planned again, alone
    assert rec.events[closed : closed + 7] == [*CLOSE, *CARRY, "lid:lift"]
    assert rec.events[closed + 7 : closed + 7 + len(opened) + len(BACK_OUT) + 1] == [
        *opened,
        *BACK_OUT,
        "aim:reach-regrip",
    ]
    (q, lift_top, lifted), *_more = kept
    assert q == pytest.approx(lift_top) and lifted is None and _more == []  # from the planned-again lift's top
    assert [r["ok"] for r in rows if r["leg"] == "reach_grip_result"] == [False, True]
    assert [r["held"] for r in rows if r["leg"] == "lift_top"] == [False, True]


def _lift_after_the_push(ctx, monkeypatch, at, then):
    """plan_lift once the arm was pushed at the close (`at`, _pushed_at_the_close): `then(real)` gives what
    it returns. Returns the calls made after the push."""
    real, calls = rlo.plan_lift, []

    def plan_lift(*a):
        if not at:
            return real(*a)
        calls.append(a[2])
        assert len(calls) <= 2, "the lift planned from where the arm stands over and over"
        return then(lambda: real(*a))

    monkeypatch.setattr(rlo, "plan_lift", plan_lift)
    return calls


def test_a_lift_that_does_not_plan_from_where_the_arm_stands_after_the_close_opens_the_fingers_and_backs_out(
    ctx, monkeypatch, tmp_path, capsys
):
    """The knob is in the fingers when the lift planned from where the arm stands after the close does not
    plan: the fingers open on it before the hand backs out, never dragging the lid off the box by its knob
    along the way down's line."""
    at = _pushed_at_the_close(ctx, monkeypatch)
    calls = _lift_after_the_push(ctx, monkeypatch, at, lambda real: (None, "no lift from here"))
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 1 and len(calls) == 1
    after = rec.events[rec.events.index("grip:close") + 1 :]
    assert "grip:open" in after and after[-1] == "home"  # opened, then backed out
    assert "lid:lift" not in after[after.index("grip:open") :]
    assert "the lid has no way off the box (no lift from here)" in capsys.readouterr().out


def test_a_lift_planned_from_where_the_arm_stands_that_is_refused_again_backs_out_once(
    ctx, monkeypatch, tmp_path, capsys
):
    """Planned from where the arm stands after the close once, not over and over: refused again (the arm
    moved once more before it flew), the lift did not start, the fingers open and the hand backs out."""
    at = _pushed_at_the_close(ctx, monkeypatch)

    def moved_again(real):
        got = real()
        ctx.client.live[3] += 0.05  # after the plan, before the flight
        return got

    calls = _lift_after_the_push(ctx, monkeypatch, at, moved_again)
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert code == 1 and len(calls) == 1
    after = rec.events[rec.events.index("grip:close") + 1 :]
    assert "grip:open" in after and after[-1] == "home"  # opened, then backed out
    assert "lid:lift" not in after[after.index("grip:open") :]
    out = capsys.readouterr().out
    assert out.count("the lift does not start where the arm stands after the close") == 1
    assert "the lift did not start" in out


@pytest.mark.parametrize("by", [0.05, 0.03], ids=["past the drift gate", "within it"])
def test_a_close_on_air_backs_out_from_where_the_arm_stands_only_where_it_stands_off_the_planned_end(
    ctx, monkeypatch, tmp_path, by
):
    """The arm 0.05 rad off where the way down was planned to end, the close on air: the way back up is
    solved from where the arm stands, not built from the planned end (which the runner's drift gate would
    refuse, the hand left at the knob). Within the gate, the way back planned from that end, as before."""
    from box_opening.constants import DRIFT_REPLAN_RAD

    at = _pushed_at_the_close(ctx, monkeypatch, by)
    real, backs = rlo._grip_backwards, []
    monkeypatch.setattr(rlo, "_grip_backwards", lambda *a: backs.append((a[-1], real(*a))) or backs[-1][1])
    aims = [(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, knuckle=[AIR, KNOB_ON])
    assert code == 0  # backed out, aimed again, gripped, and the lid set down
    q, legs = backs[0]  # the first close's way back
    if by > DRIFT_REPLAN_RAD:
        assert q == pytest.approx(at[0]) and legs[0].traj.points[0].positions == pytest.approx(at[0])
    else:
        assert q is None  # from the planned end: the runner flies it from within its gate
    assert [(r["attempt"], r["ok"]) for r in rows if r["leg"] == "reach_grip_result"] == [(1, False), (2, True)]


def test_a_ctrl_c_at_the_rest_before_the_watched_way_down_flies_no_way_down(ctx, monkeypatch, tmp_path):
    """A Ctrl+C with the arm at rest over the knob, before its last stretch down (the wait for it to stand
    still, where no goal is in flight and the client raises it at once): no grip:down is sent, and the arm is
    let go as anything raised from the way in on lets it go."""
    sent, at = _goals(ctx, monkeypatch), []

    def ctrl_c():  # the run's first wait for the arm to stand still: at the top of grip:down
        at.append(len(sent))
        raise KeyboardInterrupt

    monkeypatch.setattr(ctx.client, "wait_still", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)])
    assert at == [4] and len(sent) == 4  # the look, the way in, the way back, the grip's way in: nothing after
    assert sent[-1][1] is True  # ... the last the grip's way in, which hosted its plans
    assert ctx.client.lets_go == [4]  # let go where it stood


class _Bobbing(_Chain):
    """The fake chain with the hand's height moving with the arm's first joint (a few mm either way), so
    that a line's two ends stand at different heights; every line it is asked for kept with where it
    starts, in `asked`, and named in `calls` if a test gives it one."""

    def __init__(self, calls=None):
        super().__init__()
        self.asked, self.calls = [], calls

    def fk(self, q):
        return np.array(self.R, float), np.array([0.5, -0.4, 0.45 + 0.003 * math.sin(1000.0 * float(q[0]))])

    def straight_line(self, q0, xyz, quat, max_step_rad=None):
        self.asked.append(([float(v) for v in q0], [float(v) for v in xyz]))
        if self.calls is not None:
            self.calls.append(("line", [float(v) for v in q0], [float(v) for v in xyz]))
        return super().straight_line(q0, xyz, quat, max_step_rad)

    def walk(self, q0, xyz, quat, step_m=None, step_rad=None, max_step_rad=None):
        if self.calls is not None:
            self.calls.append(("walk", [float(v) for v in q0], [float(v) for v in xyz]))
        return super().walk(q0, xyz, quat, step_m, step_rad, max_step_rad)

    def nearest_solution(self, q_start, xyz, quat, seeds=()):
        if self.calls is not None:
            self.calls.append(("ik", [float(v) for v in q_start], [float(v) for v in xyz]))
        return super().nearest_solution(q_start, xyz, quat, seeds)


@pytest.mark.parametrize("from_press", [False, True], ids=["from the look pose", "straight from the press"])
def test_the_watched_way_down_is_armed_below_its_own_top_and_ends_at_its_own_end(
    ctx, monkeypatch, tmp_path, from_press
):
    """The watch on the way down to the knob, with an arm whose pads move along it: armed
    GRIP_TOUCH_ARM_M below where the way down starts, ending where it ends (and taking that for the
    top it may stop past: past 0) — three different heights."""
    from box_opening.tasks.press_contact import pads_z

    chain = _Bobbing()
    code, rec, _chain, _rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], chain=chain, from_press=from_press
    )
    assert code == 0
    down = rec.legs["grip:down"]
    watch = down.stop_when
    top = pads_z(chain, down.traj.points[0].positions)
    end = pads_z(chain, down.traj.points[-1].positions)
    assert watch.arm_z == pytest.approx(top - rlo.GRIP_TOUCH_ARM_M, abs=1e-9)
    assert watch.end_z == pytest.approx(end, abs=1e-9) and watch.top_z == pytest.approx(end, abs=1e-9)
    assert min(abs(top - end), abs(top - watch.arm_z), abs(end - watch.arm_z)) > 5e-4  # three heights


@pytest.mark.parametrize("from_press", [False, True], ids=["from the look pose", "straight from the press"])
def test_after_a_cut_the_next_thing_the_arm_is_asked_is_the_settle_up_by_the_touch_rise(
    ctx, monkeypatch, tmp_path, from_press
):
    """Every call the run makes of the client, the planner and the arm's IK, in order: after the cut way
    down's goal, the only thing asked is the settle's line — from where the arm was cut, to touch_rise_m
    straight above where the hand stands — and the next goal is the settle's, from there."""
    calls = []
    chain = _Bobbing(calls)
    made = _meets(ctx, monkeypatch, [0.010])
    real_execute, real_still = ctx.client.execute, ctx.client.wait_still

    def execute(traj, speed, **kw):
        calls.append(("goal", kw.get("stop_when"), [float(v) for v in traj.points[0].positions]))
        return real_execute(traj, speed, **kw)

    monkeypatch.setattr(ctx.client, "execute", execute)
    monkeypatch.setattr(ctx.client, "wait_still", lambda: (calls.append(("still",)), real_still())[1])

    class Plans(list):  # the planner's calls (_full_flow's fake _plan_motion keeps them here)
        def append(self, item):
            calls.append(("plan", item[0]))
            super().append(item)

    real_rec = _Rec

    def rec_logged():
        r = real_rec()
        r.plans = Plans()
        return r

    monkeypatch.setattr(sys.modules[__name__], "_Rec", rec_logged)
    code, rec, _chain, _rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], chain=chain, from_press=from_press
    )
    assert code == 0
    (watch,) = made
    i = next(n for n, c in enumerate(calls) if c[0] == "goal" and c[1] is watch)
    cut = [float(v) for v in rec.legs["grip:down"].traj.points[-1].positions]  # the fake arm stops at its end
    j = next(n for n in range(i + 1, len(calls)) if calls[n][0] == "goal")
    (between,) = calls[i + 1 : j]  # one thing asked between the cut and the next goal ...
    kind, q0, xyz = between
    _R, t = chain.fk(cut)
    assert kind == "line" and q0 == pytest.approx(cut)  # ... a line from where the arm was cut ...
    assert xyz[:2] == pytest.approx(list(t[:2]))  # ... straight up ...
    assert xyz[2] - float(t[2]) == pytest.approx(rlo.touch_rise_m(ctx.model))  # ... by the touch rise
    assert rlo.touch_rise_m(ctx.model) > 0
    assert calls[j][1] is None and calls[j][2] == pytest.approx(cut)  # the settle's goal, from there
    assert rec.legs["grip:settle"].traj.points[0].positions == pytest.approx(cut)


@pytest.mark.parametrize("end", ["rejected", "stopped"])
def test_a_look_pose_grip_whose_watched_way_down_fails_backs_out_or_stops_as_it_failed(
    ctx, monkeypatch, tmp_path, capsys, end
):
    """The watched way down from the look pose (the 5th goal: the look, the press's way in and back, the
    grip's way in) turned down by the driver: the fingers stand open over the knob, nothing touched — back
    out the grip's way from where the arm stands (the way in's end, not the way down's), home, exit 1.
    Stopped part way: the arm holds where it stopped, let go there, nothing more sent, exit 1."""
    sent = _goals(ctx, monkeypatch)
    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0)],
        ends={5: trp.REJECTED if end == "rejected" else trp.STOPPED},
    )
    assert code == 1 and "grip:close" not in rec.events
    down = rec.legs["grip:down"]
    assert sent[4][0] is down.stop_when  # the 5th goal: the watched way down
    (watched,) = (r for r in rows if r["leg"] == "grip_watch")
    assert watched["met"] is False
    out = capsys.readouterr().out
    if end == "rejected":
        assert ctx.client.lets_go == [] and rec.events[-1] == "home"
        # the way back up from where the arm stands: the way in's end, the top of the way down
        assert rec.legs["grip:up"].traj.points[0].positions == pytest.approx(down.traj.points[0].positions)
        assert rec.legs["grip:up"].traj.points[0].positions != pytest.approx(down.traj.points[-1].positions)
        assert "the last stretch down to the knob did not start" in out
    else:
        assert ctx.client.lets_go == [5] and len(sent) == 5  # let go where it stopped, nothing sent after
        assert rec.events[-1] == "grip:down" and "STOP: the way down to the knob stopped during grip:down" in out


def test_a_back_out_with_no_way_up_from_where_the_arm_stands_stops_and_lets_go(ctx, monkeypatch, tmp_path, capsys):
    """The watched way down turned down by the driver, and the real depth_press.rise_back_up on the grip's
    stroke from where the arm stands: the fake arm's pads stand still, so no sample of the stroke stands
    15 mm over them and it finds no join; the straight line up to the stroke's start is then none (the fake
    arm's tool stands there already) and the walk from there back to the look pose finds nothing (the fake
    chain walks nowhere) — the run stops, the arm let go where it stands, nothing more sent, exit 1."""
    real_rise = dp.rise_back_up
    joins = []

    def rise(chain_, stroke, q, join_above_m=dp.RISE_JOIN_ABOVE_M):
        if len(ctx.client.executed) < 5:  # the press's way back off its hold, as every full flow's
            return [list(q), list(stroke.q0)]
        joins.append(real_rise(chain_, stroke, q, join_above_m))  # the grip's, after its way down
        return joins[-1]

    sent = _goals(ctx, monkeypatch)
    code, rec, _chain, _rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], ends={5: trp.REJECTED}, rise=rise
    )
    assert code == 1
    assert joins and joins[-1] is None  # the real join, on the grip's stroke, from where the arm stands
    assert len(sent) == 5 and ctx.client.lets_go == [5]  # nothing sent after the way down, let go there
    assert "grip:up" not in rec.events and "grip:close" not in rec.events
    out = capsys.readouterr().out
    assert "no way back from where the hand stands" in out and "no way back up the grip's line" in out


class _PadsArm:
    """An arm whose first three joints are where its closed pads stand (the hand's axes the world's, the
    tool DOWN_CONTACT_TOOL off them): its straight lines and walks go there in 2 mm steps."""

    limits = [(None, None)] * 7

    def fk(self, q):
        return np.eye(3), np.asarray([float(v) for v in q[:3]], float) - np.asarray(dp.DOWN_CONTACT_TOOL, float)

    def straight_line(self, q0, xyz, quat, max_step_rad=None):
        a = np.asarray([float(v) for v in q0], float)
        b = a.copy()
        b[:3] = np.asarray(xyz, float) + np.asarray(dp.DOWN_CONTACT_TOOL, float)
        n = max(1, int(math.ceil(float(np.abs(b - a).max()) / 0.002)))
        return [list(a + (b - a) * (k / n)) for k in range(n + 1)], None

    def walk(self, q0, xyz, quat, step_m=None, step_rad=None, max_step_rad=None):
        return self.straight_line(q0, xyz, quat)


def _grip_way_on_pads_arm(ctx, monkeypatch):
    """The grip's way from the look pose on _PadsArm: its stroke (grip_descent) straight down from the pads
    at 0.45 to 0.40, the look pose 50 mm back and up from where it starts. Returns (way, arm)."""
    from box_opening.runtime import approach

    arm = _PadsArm()
    monkeypatch.setattr(approach, "_chain", lambda: arm)
    monkeypatch.setattr(dp, "line_refusal", lambda chain, pts: None)
    ctx.model = ContainerModel.load(PINK)
    q0 = [0.6, -0.2, 0.45, 0.0, 0.0, 0.0, 0.0]
    stroke, why = rlo.grip_descent(arm, load_press_demo(PINK), q0, [0.0, 0.0, 0.0, 1.0], 0.40 + rlo.GRIP_BELOW_LID_M)
    assert why is None and stroke.legs[-1][1][-1][2] == pytest.approx(0.40)
    look = [0.55, -0.2, 0.50, 0.0, 0.0, 0.0, 0.0]
    way = SimpleNamespace(
        stroke=stroke, move=[look], down=SimpleNamespace(pts=None, walked=False), slide=None, plan=stroke
    )
    return way, arm


def test_a_back_out_from_above_the_grips_end_joins_its_stroke_and_ends_where_it_began(ctx, monkeypatch):
    """The real depth_press.rise_back_up on the grip's stroke, the arm's pads 12 mm over its planned end
    (where a settle leaves them after a cut 3 mm higher): 'grip:up' from where the arm stands onto the
    first of the stroke's samples 15 mm or more over that, and up it to where it began (stroke.q0)."""
    way, arm = _grip_way_on_pads_arm(ctx, monkeypatch)
    q = [0.6, -0.2, 0.412, 0.0, 0.0, 0.0, 0.0]
    legs = rlo._grip_backwards(ctx, way, rlo._full_world(ctx), q)
    up = legs[0]
    pts = [list(p.positions) for p in up.traj.points]
    assert up.name == "grip:up" and pts[0] == pytest.approx(q) and pts[-1] == pytest.approx(way.stroke.q0)
    assert all(p[2] >= 0.412 + dp.RISE_JOIN_ABOVE_M - 1e-9 for p in pts[1:])  # joined 15 mm or more up
    assert pts[1][2] < 0.412 + dp.RISE_JOIN_ABOVE_M + 0.002 + 1e-9  # ... on the first sample that high


def test_a_back_out_off_the_grips_stroke_goes_straight_up_to_where_the_tool_began(ctx, monkeypatch):
    """Where rise_back_up finds no join, the back-out's first line is the straight line up to where the grip's
    stroke began: it ends with the tool where it stood at the stroke's start (fk(q0)), above where the arm
    stands — the tool's point, not the pads'."""
    way, arm = _grip_way_on_pads_arm(ctx, monkeypatch)
    monkeypatch.setattr(dp, "rise_back_up", lambda chain_, stroke, q, join_above_m=None: None)
    q = [0.6, -0.2, 0.412, 0.0, 0.0, 0.0, 0.0]
    ctx.client.live = list(q)
    legs = rlo._grip_backwards(ctx, way, rlo._full_world(ctx), q)
    up = legs[0]
    end = list(up.traj.points[-1].positions)
    _R, t_end = arm.fk(end)
    _R, t_q0 = arm.fk(way.stroke.q0)
    _R, t_here = arm.fk(q)
    assert up.name == "grip:up" and list(up.traj.points[0].positions) == pytest.approx(q)
    assert list(t_end) == pytest.approx(list(t_q0)) and list(t_q0) == pytest.approx(way.stroke.t0)
    assert t_end[2] > t_here[2] + 0.03  # up, by the 38 mm the pads came down
    assert legs[-1].name == "reach:slide-out"  # ... then the walk back to the look pose


@pytest.mark.parametrize("raised", [ValueError("boom"), KeyboardInterrupt(), "aborted"])
def test_carry_planning_that_fails_at_the_rise_s_top_is_no_plan_ahead_and_a_ctrl_c_still_ends_the_run(
    ctx, monkeypatch, tmp_path, raised
):
    """The grip straight from the press, the carry and home planned with the arm at the rise's top
    (CarrySearch.finish): what it raises is noted and taken for no plan made ahead, as the client took it
    when the way down hosted it — the lift planned from where the hand stands, the close and the lift on
    their own, the spot after them, the lid off. A Ctrl+C there (KeyboardInterrupt, or the planner's
    LookaheadAborted) ends the run."""
    from box_opening.runtime import abort

    exc = abort.LookaheadAborted("a Ctrl+C while the lookahead planned") if raised == "aborted" else raised

    def finish(self):
        raise exc

    monkeypatch.setattr(rlo.CarrySearch, "finish", finish)
    if not isinstance(exc, ValueError):
        with pytest.raises(KeyboardInterrupt):
            _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], from_press=True)
        assert len(ctx.client.executed) == 3  # the look, the way in, the rise: nothing after it
        return
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], from_press=True)
    assert code == 0
    (failed,) = (r for r in rows if r["leg"] == "grip_ahead_failed")
    assert failed["why"] == "ValueError: boom"
    runs = [names for names, _g in _executions(rec)]
    assert (
        ["grip:down"] in runs and LIFTED in runs and CLEAR in runs and CLEAR + CARRY not in runs
    )  # the lift on its own
    assert rec.events.index("grip:down") < rec.events.index("grip:close")


def test_the_watch_row_says_where_the_wait_for_rest_before_the_way_down_timed_out(ctx, monkeypatch, tmp_path):
    """The arm not still within the wait before the watched way down: it flies all the same, and its row
    says so."""
    monkeypatch.setattr(ctx.client, "wait_still", lambda: (1.2, True))
    code, _rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], from_press=True)
    assert code == 0
    (watched,) = (r for r in rows if r["leg"] == "grip_watch")
    assert watched["still_timed_out"] is True


def test_with_grip_touch_off_every_grip_flies_as_before_it_was_watched(ctx, monkeypatch, tmp_path):
    """GRIP_TOUCH off, the owner's way back in one line: the grip straight from the press comes down unwatched,
    hosting the carry and home; no wait for the arm to stand still before it (nor, since 2026-12-04, before
    the close), no watch notes."""
    monkeypatch.setattr(rlo, "GRIP_TOUCH", False)
    sent = _goals(ctx, monkeypatch)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], from_press=True)
    assert code == 0
    runs = [names for names, _g in _executions(rec)]
    assert runs == [["reach:look"], WAY_IN, FROM_PRESS, ["grip:down"], CLOSE + CARRY, RELEASED, HOMED]
    down = rec.legs["grip:down"]
    assert down.stop_when is None
    assert [s[1] for s in sent if s[2] == pytest.approx(down.traj.points[0].positions)][-1] is True  # it hosts
    assert not [r for r in rows if r["leg"] in ("grip_watch", "grip_touch")]
    assert [r["before"] for r in rows if r["leg"] == "still"] == []


def test_a_hand_that_did_not_rise_clear_of_the_knob_does_not_come_down_on_it(ctx, monkeypatch, tmp_path, capsys):
    """The arm measured its pads less than GRIP_RISE_LEAST_M over the hold at the rise's top: the fingers may
    not have left the popped knob, and the way down would press it shut. No way down: back to the look pose,
    the look to judge the knob, the grip from there. Nothing is planned at the rise's top for a way down
    that will not fly: the carry and home of the grip straight from the press are never planned."""
    monkeypatch.setattr(rlo, "GRIP_RISE_LEAST_M", 1.0)  # the fake arm never gets there
    planned_down = []
    real_down = rlo.grip_ahead_down
    monkeypatch.setattr(rlo, "grip_ahead_down", lambda first: (planned_down.append(1), real_down(first))[1])
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], from_press=True)
    assert planned_down == []
    (refused,) = (r for r in rows if r["leg"] == "reach_grip_refused" and r.get("from_press"))
    assert refused["why"].startswith("rose ")
    i = rec.events.index("grip:rise")
    assert "grip:down" not in rec.events[i : i + 3]  # the rise, the open, and no way down after them
    assert "not coming down on it" in capsys.readouterr().out
    assert code == 0  # the look saw the knob up and the grip from the look pose took the lid off


def test_a_grip_from_the_press_on_air_goes_back_to_the_look_pose_and_grips_from_there(ctx, monkeypatch, tmp_path):
    """The close straight from the press reads air: nothing lifted; the
    hand goes back up the stroke and down backwards to the look pose (the
    fingers shut on nothing: not opened first), the look sees the knob up,
    and the grip from there (attempt 1) takes the lid off."""
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], knuckle=[AIR, KNOB_ON], from_press=True
    )
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *FROM_PRESS,
        "grip:down",
        *CLOSE,
        *CARRY,
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    results = [(r["attempt"], r["ok"], r.get("from_press")) for r in rows if r["leg"] == "reach_grip_result"]
    assert results == [(0, False, True), (1, True, None)]
    looks = [(r["attempt"], r["held"]) for r in rows if r["leg"] == "grip_close_look"]
    assert looks == [(0, False), (1, True)]


def test_a_knob_not_up_after_the_grip_from_the_press_is_pressed_once_more_from_the_look_pose(
    ctx, monkeypatch, tmp_path, capsys
):
    """The knob did not pop: the grip straight from the press closes on
    air, the hand goes back to the look pose, the look reads the knob down
    (twice), and the press once more is as ever: its way back, the look,
    and the grip from the look pose — no second grip from the press."""
    aims = [(BUTTON, 0.4), (BUTTON, 2.0), (BUTTON, 1.5), (UP, 8.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, knuckle=[AIR, KNOB_ON], from_press=True)
    assert code == 0
    press = [*WAY_IN, "hold"]
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *press,
        *FROM_PRESS,
        "grip:down",
        *CLOSE,
        *CARRY,
        *BACK,
        "aim:reach-after",
        "aim:reach-after",
        *press,
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    assert rec.events.count("grip:rise") == 1
    assert "pressing once more — the same press, from the look pose" in capsys.readouterr().out


@pytest.mark.parametrize(
    "check_open, felt",
    [(False, True), (False, False), (True, True)],
    ids=["off, the grip from the hold missed", "off, no hold felt", "on, as flown"],
)
def test_check_open_off_takes_the_box_for_open_after_the_press_and_on_looks_and_presses_once_more(
    ctx, monkeypatch, tmp_path, capsys, check_open, felt
):
    """Owner 2026-12-03: "after the press, assume the box opened" (check_open, off by default). The knob did not
    pop, and every look would read it down. Off: one press, and where the grip straight from its hold closes on
    air, or no hold felt the button to grip from, the arm is back at the look pose and the grip from there takes
    the lid off — no look from over the lid (HOVER_CHECK on, as on the robot), none from the look pose, no press
    once more. On: the run as flown to 2026-12-03, the look reading the knob down and the press once more.
    Off with no hold felt (review of #95, 2026-12-04): the box may still be latched, so the knob is looked at once
    from the look pose (here it reads up), and the lid comes off, no press once more."""
    aims = (
        [(BUTTON, 0.4), (BUTTON, 2.0), (BUTTON, 1.5), (UP, 8.0)] if felt or check_open else [(BUTTON, 0.4), (UP, 8.0)]
    )

    def not_felt(*_a):  # 2026-12-03 20:48:13: NOTHING PRESSED (4 N), the push refused, nothing held
        return dp.DepthPress(free=True, contact=True, felt=False, judged=False, press_n=4.0)

    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        aims,
        knuckle=[AIR, KNOB_ON] if felt else KNOB_ON,
        from_press=True,
        hover=not check_open,
        before_hold=None if felt else not_felt,
        check_open=check_open,
    )
    assert code == 0
    press = [*WAY_IN, "hold"]
    missed = [*FROM_PRESS, "grip:down", *CLOSE, *CARRY, *BACK]
    lid_off = [*GRIP, *CLOSE, *CARRY, *HOME]
    out = capsys.readouterr().out
    if check_open:
        looks = ["aim:reach-after", "aim:reach-after"]
        assert rec.events == ["reach:look", "aim:reach-aim", *press, *missed, *looks, *press, *BACK, looks[0], *lid_off]
        assert not [r for r in rows if r["leg"] == "check_open"]
        return
    (note,) = (r for r in rows if r["leg"] == "check_open")
    results = [(r["attempt"], r["ok"]) for r in rows if r["leg"] == "reach_grip_result"]
    assert note["on"] is False and "pressing once more" not in out
    if not felt:
        assert rec.events == ["reach:look", "aim:reach-aim", *press, *BACK, "aim:reach-after", *lid_off]
        assert note["why"] == "no hold felt the button: the knob looked at" and results == [(1, True)]
        assert "no hold felt the button: the knob is looked at once" in out
        return
    assert rec.events == ["reach:look", "aim:reach-aim", *press, *missed, *lid_off]
    assert not [r for r in rows if r["leg"] in ("hover", "reach_knob")]  # no look after the press, from anywhere
    assert note["why"] == rlo._MISSED and results == [(0, False), (1, True)]
    assert "the box is taken for open (check_open off)" in out


def test_check_open_off_after_an_unfelt_press_a_flush_knob_stops_and_goes_home(ctx, monkeypatch, tmp_path, capsys):
    """Review of #95 (2026-12-04): with check_open off the loop has one press, and the last press was asked as
    PRESSES (2): an unfelt press whose look then read the knob flush said "pressing once more", left the loop,
    and took the lid off a latched box. The last press is the loop's own: it stops, home, nothing gripped."""
    aims = [(BUTTON, 0.4), (BUTTON, 1.0), (BUTTON, 1.0)]

    def not_felt(*_a):
        return dp.DepthPress(free=True, contact=True, felt=False, judged=False, press_n=4.0)

    code, rec, _chain, _rows = _full_flow(
        ctx, monkeypatch, tmp_path, aims, from_press=True, before_hold=not_felt, check_open=False
    )
    out = capsys.readouterr().out
    assert code == 1 and rec.events[-1] == "home" and ctx.client.gripper_sent == []
    assert "pressing once more" not in out and "STOP: pressed 1 time and the knob is not up" in out


def test_the_spot_before_the_press_is_tried_only_while_the_rest_of_the_run_fits_its_time():
    """Review of #95 (2026-12-04): the spot search before the press plans up to 8 carries and never asked the
    run's clock. A further spot is tried only with AFTER_SPOT_S and END_S left; a run nothing times tries on."""
    clock = SimpleNamespace(left_s=lambda: None)
    assert rlo._spot_before_late(clock) is None
    clock.left_s = lambda: rlo.AFTER_SPOT_S + rlo.END_S + 1.0
    assert rlo._spot_before_late(clock) is None
    clock.left_s = lambda: 40.0
    assert (
        rlo._spot_before_late(clock) == "40 s of the run's time are left, and the press, the lid off and home take 53"
    )


RIM = 0.147  # the knuckle closed on the box's rim: below the grip band, on something else
CHORD = 0.65  # ... stalled between the band's top and an empty close: on something 4-26 mm thick


def test_the_fingers_are_shut_before_the_press_once_more(ctx, monkeypatch, tmp_path):
    """A grip straight from the press that closed on something else (the rim)
    backs out with the fingers opened; the look then reads the knob down. The
    press once more must not fly with open fingers (an open aperture strikes
    the lid and can still read "pressed"): a press:close at the look pose
    first, which reads shut, then the press, the look and the grip."""
    aims = [(BUTTON, 0.4), (BUTTON, 2.0), (BUTTON, 1.5), (UP, 8.0)]
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, aims, knuckle=[RIM, AIR, KNOB_ON], from_press=True)
    assert code == 0
    first, second = [i for i, e in enumerate(rec.events) if e == "reach:re-aim"][:2]
    between = rec.events[first:second]
    assert between.count("press:close") == 1 and between.index("press:close") > between.index("grip:close")
    assert rec.events.count("press:close") == 1


def test_fingers_that_stay_open_stop_the_press_once_more(ctx, monkeypatch, tmp_path, capsys):
    """The close before the press once more does not read shut (here it
    stops on something): nothing is pressed, home."""
    aims = [(BUTTON, 0.4), (BUTTON, 2.0), (BUTTON, 1.5), (UP, 8.0)]
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, aims, knuckle=[RIM, RIM], from_press=True)
    assert code == 1 and rec.events[-1] == "home"
    assert rec.events.count("depth:press") == 1  # the first press only
    assert "the fingers are not shut; nothing was pressed" in capsys.readouterr().out


def test_a_grip_that_stalls_on_something_opens_before_it_backs_out(ctx, monkeypatch, tmp_path):
    """A close that stops above the grip band but short of shut (CHORD) counts
    as on air for the retry, yet something stands between the pads: they open
    before the hand backs up the stroke, or it would carry that back up. A
    close that reached its target (AIR) backs out shut: nothing to carry."""
    code, rec, _chain, _rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], knuckle=[CHORD, KNOB_ON], from_press=True
    )
    assert code == 0
    after = rec.events[rec.events.index("grip:close") :]
    assert after[after.index("grip:close") + 1 : after.index("depth:rise")].count("grip:open") == 1
    code, rec, _chain, _rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], knuckle=[AIR, KNOB_ON], from_press=True
    )
    after = rec.events[rec.events.index("grip:close") :]
    assert code == 0 and "grip:open" not in after[: after.index("depth:rise")]


def test_where_the_grip_from_the_press_does_not_fly_the_way_back_and_the_look_follow(
    ctx, monkeypatch, tmp_path, capsys
):
    """No straight rise off the button, or none down to the knob: nothing
    moves for it; the way back to the look pose, the look and the grip from
    there, as ever."""
    monkeypatch.setattr(
        rlo, "grip_from_hold_lines", lambda ctx_, way, q, **k: (None, None, "the rise off the button (no IK)")
    )
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], from_press=True)
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    (refused,) = (r for r in rows if r["leg"] == "reach_grip_refused")
    assert refused["attempt"] == 0 and refused["from_press"] is True
    assert (
        "no grip straight from the press (the rise off the button (no IK)): back to the look pose"
        in capsys.readouterr().out
    )


def test_with_the_grip_from_the_press_the_video_records_from_the_press_on(ctx, monkeypatch, tmp_path):
    """The lid video starts as the first press does, the grip following its
    hold: before the way in, and its end the run's."""
    made, made_rec = _videoed(ctx, monkeypatch)
    real = _Rec

    def rec_kept():
        r = real()
        made_rec[0] = r
        return r

    monkeypatch.setattr(sys.modules[__name__], "_Rec", rec_kept)
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], from_press=True)
    assert code == 0
    (v,) = made
    assert "hold" not in v.started and "reach:re-aim" not in v.started
    steps = [t.split(" ")[0].rstrip(":") for t in v.said if not t.startswith("overlay")]
    assert steps == ["GRIP", "CLOSE", "RELEASE"] and "straight from the press" in v.said[0]
    assert v.finished[0] == "the end: the lid set down, the arm home"


# ---- a high counter (the chair study's 0.86 / 0.91 m side cabinets) ----------------------


class _HandAt(_Chain):
    """The fake chain with the hand standing at height `z` (fk), at `R` (the
    fake's own where none is said), and a walk that flies (straight to its
    end, its asks kept)."""

    def __init__(self, z, refuse=(), unreachable=(), R=None):
        super().__init__(refuse, unreachable)
        self.z = z
        if R is not None:
            self.R = R
        self.walks = []

    def fk(self, q):
        return np.array(self.R, float), np.array([0.5, -0.4, self.z])

    def walk(self, q0, xyz, quat, step_m=None, step_rad=None, max_step_rad=None):
        self.walks.append(dict(xyz=list(xyz), step_m=step_m, step_rad=step_rad, max_step_rad=max_step_rad))
        return [list(q0), [v + 0.01 for v in q0]], None


def _carry_floor(ctx):
    from box_opening.primitives.core import CARRY_CLEAR_M, tcp_z

    m = ctx.model
    return tcp_z(ctx.cpose.xyz[2] + m.dims[2] + m.lid_dims[2] + CARRY_CLEAR_M)


def _grip_z(ctx, above=0.0):
    """The straight-down hand's height (trp.STRAIGHT_DOWN) with the closed pads GRIP_BELOW_LID_M
    under a lid whose top stands `above` over the cameras' top: the knob as the grip holds it."""
    m = ctx.model
    return ctx.cpose.xyz[2] + m.dims[2] + above - rlo.GRIP_BELOW_LID_M + dp.DOWN_CONTACT_TOOL[2]


def test_the_clear_after_the_lift_goes_only_as_high_as_the_carrys_floor_where_todays_does_not_fly(ctx, monkeypatch):
    """The chair study's 0.86 / 0.91 m side counters (study/fixes/highcounter): the clear up to
    clear_targets' height met joint_6's limit in every row whose lift flew and no clear did. There
    the clear goes up to the carry's floor (the held lid's underside CARRY_CLEAR_M over the box,
    lift_clear_targets), back toward the arm as far as clear_targets' first; where clear_targets'
    flies, as on every bench run, it is the one flown, nothing else asked. The box's top under that
    floor is the lid's as the grip took it where that stands higher than the cameras': the study's
    rows that met the lid 45 mm over their top carried it 0.5-5.0 mm over the rim from the clear
    the cameras' top alone put at the lift's top."""
    from box_opening.runtime import approach
    from box_opening.worlds import planned_top_z

    floor = _carry_floor(ctx)
    want = planned_top_z(ctx.model, ctx.cpose) + rp.HOME_CLEAR_M + rp.CLEAR_EXTRA_M  # the fake hand: no lean
    assert want > floor + 0.005
    cfg = load_press_demo(PINK)
    grip = _grip_z(ctx)  # the knob held where the cameras put the lid's top
    assert grip < floor - 0.05
    # the bench: clear_targets' first flies — the lift, then that one line, as before
    chain = _HandAt(grip, R=trp.STRAIGHT_DOWN)
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    lift, why = rlo.plan_lift(ctx, cfg, [0.0] * 7, [0, 0, 0, 1])
    assert why is None and [lg.name for lg in lift.legs] == ["lid:lift", "lid:clear"]
    assert [xyz[2] for xyz, _q in chain.lines] == pytest.approx([grip + rlo.lift_off_m(ctx.model), want])
    assert lift.back_m == pytest.approx(rp.CLEAR_BACK_M) and lift.lift_m == pytest.approx(rlo.lift_off_m(ctx.model))
    # a high counter: no line up to clear_targets' flies (joint_6), the one up to the carry's floor does
    lifted = (0.5, -0.4)
    over = [lambda xyz, q: xyz[2] > floor + 1e-6 and tuple(xyz[:2]) != lifted]
    chain = _HandAt(grip, R=trp.STRAIGHT_DOWN, refuse=over)
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    lift, why = rlo.plan_lift(ctx, cfg, [0.0] * 7, [0, 0, 0, 1])
    assert why is None and lift.back_m == pytest.approx(rp.CLEAR_BACK_M)
    assert [round(xyz[2], 6) for xyz, _q in chain.lines[1:]] == [round(want, 6)] * 2 + [round(floor, 6)]
    # the lid gripped 45 mm over the cameras' top (the study's highest contact): both clears stand over the
    # lid's top as gripped, never the cameras' alone — clear_targets' too, that much higher (box_top_z; flatbot
    # 2026-11-30 17:56: by the cameras' top the clear ended with the lid 19 mm over the canister, inside what
    # every carry keeps from it, and no carry planned)
    chain = _HandAt(_grip_z(ctx, 0.045), R=trp.STRAIGHT_DOWN)
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    lift, why = rlo.plan_lift(ctx, cfg, [0.0] * 7, [0, 0, 0, 1])
    assert why is None and lift.back_m == pytest.approx(rp.CLEAR_BACK_M)
    assert [xyz[2] for xyz, _q in chain.lines] == pytest.approx(
        [_grip_z(ctx, 0.045) + rlo.lift_off_m(ctx.model), want + 0.045]
    )
    todays = [lambda xyz, q: abs(xyz[2] - want - 0.045) < 1e-6 and tuple(xyz[:2]) != lifted]
    chain = _HandAt(_grip_z(ctx, 0.045), R=trp.STRAIGHT_DOWN, refuse=todays)
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    lift, why = rlo.plan_lift(ctx, cfg, [0.0] * 7, [0, 0, 0, 1])
    assert why is None and lift.back_m == pytest.approx(rp.CLEAR_BACK_M)
    assert [round(xyz[2], 6) for xyz, _q in chain.lines[1:]] == [round(want + 0.045, 6)] * 2 + [round(floor + 0.045, 6)]
    # ... and the lid gripped lower than the cameras put it: clear_targets' as ever, over the cameras' top
    chain = _HandAt(_grip_z(ctx, -0.02), R=trp.STRAIGHT_DOWN)
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    lift, why = rlo.plan_lift(ctx, cfg, [0.0] * 7, [0, 0, 0, 1])
    assert why is None and chain.lines[1][0][2] == pytest.approx(want)
    # and where neither flies, both are said
    chain = _HandAt(grip, R=trp.STRAIGHT_DOWN, refuse=[lambda xyz, q: tuple(xyz[:2]) != lifted])
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    lift, why = rlo.plan_lift(ctx, cfg, [0.0] * 7, [0, 0, 0, 1])
    assert lift is None and "no way up and back" in why and "up to the carry's floor: 50 mm back" in why


def test_a_lift_that_does_not_fly_its_full_height_flies_the_shorter_one_and_says_how_far(ctx, monkeypatch):
    """The chair study's high counters: the 40 mm lift met joint_6's limit 24-40 mm up in 67 of 225
    rows; where it does not fly, the lift goes LIFT_OFF_MIN_CLEAR_M past the cap (35 mm for the
    pink canister's 25 mm cap), and the LiftOff says how far (lift_m: the put-back's rise off the
    knob goes as far). Where neither flies, the full lift's refusal is the one said."""
    from box_opening.runtime import approach

    cfg = load_press_demo(PINK)
    full, short = rlo.lift_off_m(ctx.model), rlo.lift_off_m(ctx.model, rlo.LIFT_OFF_MIN_CLEAR_M)
    assert full > short and full - short == pytest.approx(rlo.LIFT_OFF_CLEAR_M - rlo.LIFT_OFF_MIN_CLEAR_M)
    lifted = (0.5, -0.4)
    chain = _HandAt(0.45, refuse=[lambda xyz, q: tuple(xyz[:2]) == lifted and xyz[2] > 0.45 + short + 1e-6])
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    lift, why = rlo.plan_lift(ctx, cfg, [0.0] * 7, [0, 0, 0, 1])
    assert why is None and lift.lift_m == pytest.approx(short) and rlo._lift_m(ctx, lift) == pytest.approx(short)
    assert [xyz[2] for xyz, _q in chain.lines[:2]] == pytest.approx([0.45 + full, 0.45 + short])
    chain = _HandAt(0.45, refuse=[lambda xyz, q: tuple(xyz[:2]) == lifted])
    chain.walk = lambda q0, xyz, quat, **k: (None, "IK did not converge")  # nor leaning further back
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    lift, why = rlo.plan_lift(ctx, cfg, [0.0] * 7, [0, 0, 0, 1])
    assert lift is None and why.startswith("the lift off the canister is not a straight line")
    assert rlo._lift_m(ctx, rlo.LiftOff([])) == pytest.approx(full)  # a LiftOff that says none: the full lift


def test_a_lift_no_straight_line_flies_goes_up_with_the_hand_leaning_further_back(ctx, monkeypatch):
    """Flatbot 2026-11-12 18:12: the knob held at the arm's reach (the box 0.71 m out, the hand
    leaning 30 deg), the lift ran out 20-28 mm up at that lean and the run backed out of an open
    box. There the lift goes the same height with the hand leaning LIFT_LEAN_DEG further back
    toward the arm by its top — the least lean first, the full lift before the shorter — and the
    clear and all after it hold that attitude (LiftOff.quat). A lift that flies straight asks no
    lean; a lean that would end the lid's low edge at the rim is not flown."""
    from box_opening.geometry import rotate_about_world_axis
    from box_opening.runtime import approach, kinematics

    cfg = load_press_demo(PINK)
    full = rlo.lift_off_m(ctx.model)
    lifted = (0.5, -0.4)
    quat = [0.0, 0.0, 0.0, 1.0]
    chain = _HandAt(0.45)
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    lift, why = rlo.plan_lift(ctx, cfg, [0.0] * 7, quat)
    assert why is None and chain.walks == [] and lift.quat == quat  # straight up flies: no lean asked
    # no line straight up at the hand's own attitude: the walk, leaning the least, to the full height
    asked = []
    chain = _HandAt(0.45, refuse=[lambda xyz, q: tuple(xyz[:2]) == lifted and tuple(q) == tuple(quat)])
    walk = chain.walk
    chain.walk = lambda q0, xyz, q, **k: (asked.append(list(q)), walk(q0, xyz, q, **k))[1]
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    lift, why = rlo.plan_lift(ctx, cfg, [0.0] * 7, quat)
    d = math.hypot(*lifted)
    leaned = list(
        rotate_about_world_axis(quat, (lifted[1] / d, -lifted[0] / d, 0.0), math.radians(rlo.LIFT_LEAN_DEG[0]))
    )
    assert why is None and lift.lift_m == pytest.approx(full) and lift.quat == pytest.approx(leaned)
    assert asked == [pytest.approx(leaned)]
    assert chain.walks == [
        dict(
            xyz=[0.5, -0.4, pytest.approx(0.45 + full)],
            step_m=kinematics.STEP_M,
            step_rad=None,
            max_step_rad=kinematics.MAX_STEP_RAD,
        )
    ]
    assert [leg.name for leg in lift.legs] == ["lid:lift", "lid:clear"]
    assert all(leg.target[2] == pytest.approx(leaned) for leg in lift.legs)  # the clear at the lift's top attitude
    # the lid's low edge: its radius times the lean's sine, of the clearance past the cap
    lid_r = 0.5 * max(ctx.model.lid_dims[0], ctx.model.lid_dims[1])
    assert rlo._lean_keeps_clear(ctx.model, rlo.LIFT_LEAN_DEG[0], rlo.LIFT_OFF_CLEAR_M)
    assert not rlo._lean_keeps_clear(
        ctx.model, math.degrees(math.asin(rlo.LIFT_OFF_MIN_CLEAR_M / lid_r)) + 0.1, rlo.LIFT_OFF_MIN_CLEAR_M
    )


def test_where_no_hand_reaches_a_spot_straight_down_the_same_spots_follow_leaning(ctx, monkeypatch):
    """Every tier straight down first, as the bench's runs chose (a straight-down spot reached is
    offered before any lean is judged); only past them all the same spots again as LeanSpots, the
    hand leaning SETDOWN_LEAN_DEG — the chair study's high counters, where no straight-down hand
    reaches its carry height over any spot. (A table seen bare all round, no room judged on it:
    the spots beside the box and the nearest.)"""
    from box_opening.runtime import approach

    monkeypatch.setattr(approach, "_chain", lambda: _Chain())
    bare = _bare(monkeypatch, ctx)
    asked = []

    def nothing_straight_down(ctx_, d, q, seeds=()):
        asked.append(d)
        return "no straight-down hand reaches its carry height 0.514" if rlo._spot_lean(d) == 0.0 else None

    gen = rlo.spot_candidates(ctx, bare, -0.07, [0.0] * 7, reach=nothing_straight_down)
    drop, tier, says = next(gen)
    assert isinstance(drop, rlo.LeanSpot) and drop.lean_deg == rlo.SETDOWN_LEAN_DEG and "leaning 20 deg" in says
    straight = [d for d in asked if rlo._spot_lean(d) == 0.0]
    assert straight and asked[: len(straight)] == straight and asked[len(straight)] is drop
    assert drop.xyz == straight[0].xyz and drop.yaw == straight[0].yaw and tier in ("beside the box", "nearest")
    assert not rlo._same_spot(drop, straight[0]) and rlo._spot_key(drop) != rlo._spot_key(straight[0])
    # a carry planned ahead to the spot straight down, the one chosen there leaning: the note says why
    ahead = rlo.CarryAhead([0.0] * 7, drop=straight[0], carry=object())
    note = rlo._ahead_note(ahead, 0.0, False, (drop, tier, says), rlo._Reach())
    assert note["why"] == "the spot chosen with the lid lifted is 0 mm from it, the hand leaning otherwise"
    # one straight-down spot reached, the third: it is offered, before any lean is judged
    asked.clear()

    def third_only(ctx_, d, q, seeds=()):
        asked.append(d)
        return None if len(asked) == 3 else "no straight-down hand reaches its carry height 0.514"

    drop, _tier, _says = next(rlo.spot_candidates(ctx, bare, -0.07, [0.0] * 7, reach=third_only))
    assert type(drop) is ContainerPose and len(asked) == 3 and all(rlo._spot_lean(d) == 0.0 for d in asked)


def test_a_leaning_set_down_lands_the_lid_as_gripped_its_centre_over_the_spot_its_lowest_point_on_the_table(
    ctx, monkeypatch
):
    """Flatbot's URDF, the pink canister's lid gripped straight down: setdown_poses for a LeanSpot
    leans the hand SETDOWN_LEAN_DEG back toward the arm, facing the spot; the lid, level as the
    grip took it, has its bottom's centre over the spot and its lowest point on the table where the
    tool meets it, the hover over that at least Place.hover_for's, the carry floor under the lid's
    lowest point. Straight down (lean 0) it is setdown_poses' own straight-down answer."""
    from box_opening.constants import HOME
    from box_opening.perception.d405 import quat_to_mat
    from box_opening.primitives.look import look_joints
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import ArmChain

    chain = ArmChain(path=flatbot_urdf(), root="arm_mount")
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    ctx.model = ContainerModel.load(PINK)
    m = ctx.model
    box = FLATBOT_BOXES[0]
    ctx.cpose = rp.cpose_for_button((box[0], box[1], LID), 0.0, m.button_offset)
    grip_quat = rp.reach_quat(m, box, 0.0)  # straight down, facing the box
    pads = np.array([box[0], box[1], LID - rlo.GRIP_BELOW_LID_M])
    tool = pads - rp._rot(grip_quat) @ np.asarray(dp.DOWN_CONTACT_TOOL)
    q_grip = chain.nearest_solution(list(HOME), tool, grip_quat, seeds=(look_joints(HOME),))
    assert q_grip is not None
    spot = (box[0] - 0.05, box[1] - 0.20, LID - 0.121)
    lean = rlo.LeanSpot(xyz=spot, yaw=0.3)
    quat, contact, hover = rlo.setdown_poses(ctx, lean, held=q_grip)
    R = np.asarray(quat_to_mat(*quat), float)
    assert math.degrees(rp.hand_lean(R)) == pytest.approx(rlo.SETDOWN_LEAN_DEG, abs=1e-6)
    assert quat == pytest.approx(rp.reach_quat(m, spot[:2], rlo.SETDOWN_LEAN_DEG))
    # the lid in the tool frame as gripped: level, its top GRIP_BELOW_LID_M over the pads
    Rg = np.asarray(chain.fk(q_grip)[0], float)
    top = np.asarray(dp.DOWN_CONTACT_TOOL) + Rg.T @ np.array([0.0, 0.0, rlo.GRIP_BELOW_LID_M])
    n = R @ (Rg.T @ np.array([0.0, 0.0, 1.0]))
    bottom = np.asarray(contact) + R @ top - m.lid_dims[2] * n
    assert bottom[:2] == pytest.approx(spot[:2], abs=1e-9)
    tilt = math.acos(float(n[2]))
    assert math.degrees(tilt) == pytest.approx(rlo.SETDOWN_LEAN_DEG, abs=0.5)  # a level grip: tilted by the lean
    assert bottom[2] - 0.5 * m.lid_dims[0] * math.sin(tilt) == pytest.approx(spot[2], abs=1e-9)  # lowest point
    assert hover[:2] == pytest.approx(contact[:2]) and hover[2] >= contact[2] + m.hover_standoff + m.lid_dims[2] - 1e-9
    # leaning 0, held straight down: the straight-down set-down's own contact and hover
    flat = rlo.LeanSpot(xyz=spot, yaw=0.0, lean_deg=0.0)
    assert rlo.setdown_poses(ctx, flat, held=q_grip) == rlo.setdown_poses(ctx, ContainerPose(xyz=spot, yaw=0.0))
    _q, c0, h0 = rlo._lean_setdown_poses(ctx, flat, q_grip)
    _q, c1, h1 = rlo.setdown_poses(ctx, ContainerPose(xyz=spot, yaw=0.0))
    assert c0 == pytest.approx(c1, abs=1e-5) and h0 == pytest.approx(h1, abs=1e-5)  # the IK's grip to 1e-4 rad
    with pytest.raises(ValueError):
        rlo.setdown_poses(ctx, lean)  # leaning, the lid's grip is needed


def test_a_carry_the_planner_refuses_inside_its_limit_margin_is_the_arms_own_walk(ctx, monkeypatch):
    """The chair study's high counters: the planner refused the carry START_IN_LIMIT_MARGIN or
    GOAL_IN_LIMIT_MARGIN in 58 of the rows whose lid came up (joint_6 0.026-0.085 rad from its
    limit where the clear ends). There the carry flies as the arm's own walk to the same hover
    (walk_carry: CARRY_WALK_STEP_M, CARRY_WALK_STEP_RAD, kinematics.MAX_STEP_RAD), a plan-free
    'lid:carry' at the free-air lines' speed, the set-down's lines after it as ever; any other
    refusal is the carry's refusal, as before."""
    from box_opening.runtime import approach
    from box_opening.runtime import kinematics as kin

    cfg = load_press_demo(PINK)
    chain = _HandAt(0.45)
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    drop = ContainerPose(xyz=(0.40, -0.30, -0.07), yaw=0.0)
    why_planner = ["START_IN_LIMIT_MARGIN: start: arm_joint_6 is 0.043 rad from its position limit"]

    def refuses(ctx_, state, name, target, world, speed):
        raise RuntimeError("planning failed for %s: %s" % (name, why_planner[0]))

    monkeypatch.setattr(rp, "_plan_motion", refuses)
    carry, why = rlo.plan_carry(ctx, cfg, [0.0] * 7, drop)
    assert why is None and [lg.name for lg in carry.legs] == ["lid:carry", "place:down", "place:touch"]
    walk = carry.legs[0]
    assert walk.plan_free and walk.speed == pytest.approx(rp.free_line_speed(ctx)) and walk.gains == dp.COMPLIANT_GAINS
    _quat, _contact, hover = rlo.setdown_poses(ctx, drop)
    assert chain.walks == [
        dict(xyz=hover, step_m=rlo.CARRY_WALK_STEP_M, step_rad=rlo.CARRY_WALK_STEP_RAD, max_step_rad=kin.MAX_STEP_RAD)
    ]
    why_planner[0] = "GOAL_IN_LIMIT_MARGIN: goal: arm_joint_6 is 0.020 rad from its position limit"
    carry, why = rlo.plan_carry(ctx, cfg, [0.0] * 7, drop)
    assert why is None and carry.legs[0].plan_free and len(chain.walks) == 2
    why_planner[0] = "MotionGenStatus.IK_FAIL"
    carry, why = rlo.plan_carry(ctx, cfg, [0.0] * 7, drop)
    assert carry is None and why == "the carry (MotionGenStatus.IK_FAIL)" and len(chain.walks) == 2


def test_a_carry_the_planner_swings_wide_is_the_arms_own_walk_before_anything_is_merged_with_it(ctx, monkeypatch):
    """Flatbot 2026-11-12 18:42: the planner's carry took arm_joint_2 0.444 rad against the 0.444 the
    runner's sanity gate allows. The gate judges every leg of an execution before anything moves, so it
    refused the close, the lift and the set-down merged with that carry, and the run read the refusal as
    a grip that missed: the knob was up and no finger closed on it. The carry is judged by that gate
    where it is planned: one that swings is the arm's own walk to the same hover (walk_carry), and a spot
    neither reaches is refused there, for the next."""
    import copy

    from conftest import leg as make_leg

    from box_opening.primitives.core import PlanState
    from box_opening.runtime import approach
    from box_opening.runtime.guards import sanity_violations

    cfg = load_press_demo(PINK)
    chain = _HandAt(0.45)
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    drop = ContainerPose(xyz=(0.40, -0.30, -0.07), yaw=0.0)

    def swings(ctx_, state, name, target, world, speed):
        start = list(state.joints)
        lg = make_leg(name, start=start, end=[v + 0.05 for v in start], speed=speed, world=world[0])
        out = copy.deepcopy(lg.traj.points[0])
        out.positions = [start[0], start[1] + 0.05 + rlo.SANITY_MARGIN_RAD + 0.01, *start[2:]]
        lg.traj.points.insert(1, out)  # joint 2 out past the gate's allowance and back
        lg.target = target
        return lg, state

    monkeypatch.setattr(rp, "_plan_motion", swings)
    assert sanity_violations(
        swings(ctx, PlanState(joints=[0.0] * 7, chain=0), "lid:carry", None, ("full",), 1.0)[0].traj, 0.35
    )
    carry, why = rlo.plan_carry(ctx, cfg, [0.0] * 7, drop)
    assert why is None and [lg.name for lg in carry.legs] == ["lid:carry", "place:down", "place:touch"]
    assert carry.legs[0].plan_free and len(chain.walks) == 1  # the walk, to the same hover
    assert chain.walks[0]["xyz"] == rlo.setdown_poses(ctx, drop)[2]
    assert not sanity_violations(carry.legs[0].traj, rlo.SANITY_MARGIN_RAD)
    # no walk there either: the spot's carry is refused where it is planned, and says both
    chain.walk = lambda q0, xyz, quat, **k: (None, "IK did not converge 40% of the way")
    carry, why = rlo.plan_carry(ctx, cfg, [0.0] * 7, drop)
    assert carry is None and "swings wide" in why and "walked: IK did not converge" in why


def test_the_way_down_to_a_knob_is_planned_for_the_lid_as_touched_where_that_stands_higher(ctx, monkeypatch):
    """Flatbot 2026-11-12 18:42: the arm's touch put the lid 44 mm over where the wrist camera put the
    button. The grip's way in from the look pose, planned for the camera's height, ended with the pads 22
    mm over the grip's end, too low to come down from ("the hand does not come down to the knob"). The
    way in is planned for the higher of the two; a lid the touch puts at or under the cameras' button
    changes nothing."""
    cfg = load_press_demo(PINK)
    asked = []

    def reach(ctx_, cfg_, button, tilt, need_stroke=True, q=None):
        asked.append(tuple(button))
        return None, None, "stop here"

    monkeypatch.setattr(rp, "reach_from_here", reach)
    assert rlo.solve_grip_way(ctx, cfg, (0.5, -0.4, 0.313), 30.0, [0.0] * 7, 0.357) == (None, "stop here")
    assert rlo.solve_grip_way(ctx, cfg, (0.5, -0.4, 0.313), 30.0, [0.0] * 7, 0.300) == (None, "stop here")
    assert asked == [(0.5, -0.4, 0.357), (0.5, -0.4, 0.313)]


def test_the_scene_cloud_is_moved_by_the_cameras_error_at_the_box_but_not_by_a_rough_fit(ctx):
    """_scene_cloud moves the scene camera's table points by where the arm found the box against
    where the scene put it: the camera's error. A ROUGH fix (a box the frame cut, scene_source.
    SCENE_ROUGH) is off by its own fit, which is not the camera's: its cloud is kept as measured."""
    from box_opening.models.container import ContainerPose

    table = np.array([[0.40, -0.30, TABLE_Z], [0.45, -0.35, TABLE_Z]])
    off = ContainerPose(xyz=(ctx.cpose.xyz[0] - 0.03, ctx.cpose.xyz[1], ctx.cpose.xyz[2]), yaw=ctx.cpose.yaw)
    careful = SimpleNamespace(pose=off, table_points=table, table_z_scene=TABLE_Z)
    pts, tz = rlo._scene_cloud(ctx, careful, None, TABLE_Z)
    assert tz == TABLE_Z and pts[:, 0] == pytest.approx(table[:, 0] + 0.03)
    rough = SimpleNamespace(pose=off, table_points=table, table_z_scene=TABLE_Z, rough=True)
    pts, _tz = rlo._scene_cloud(ctx, rough, None, TABLE_Z)
    assert pts == pytest.approx(table)


# ---- 2026-11-17: the lid is let go only resting on the table (owner: "the arm dropped the lid off the table") ----
# What the runs of 2026-11-13 and 11-17 recorded, replayed (setdown_flown: the numbers, off their run files).


class _Z:
    """A chain whose first joint is the tool frame's height; the hand straight down."""

    def fk(self, q):
        return np.diag([1.0, -1.0, -1.0]), np.array([0.0, 0.0, float(q[0])])


def _run1(monkeypatch, chain=None):
    """2026-11-17 16:40's inputs to the lid's spot: the box where the run had it, the table as the wrist
    survey's fix measured it, the room map it chose on."""
    from box_opening.runtime import approach

    ctx = SimpleNamespace(
        model=ContainerModel.load(PINK),
        cpose=ContainerPose(xyz=(*flown.RUN1_BOX_XY, flown.RUN1_TABLE_Z), yaw=0.0),
        worlds=SimpleNamespace(table_extent=flown.RUN1_EXTENT),
        held_xy=None,
        client=None,
    )
    monkeypatch.setattr(approach, "_chain", lambda: chain or _Chain())
    return ctx, flown.run1_map()


def test_run_1s_spot_in_front_of_the_tables_edge_is_no_longer_a_spot(monkeypatch):
    """Flatbot 2026-11-17 16:40: "lid goes to [0.52, -0.42, 0.205] ... nothing reads clear (nowhere in x
    0.28 to 0.65 ... has room ...): the most room seen, the lid 67 mm short", with the table measured over
    x 0.64..1.15. On that run's own map and extent: that spot is not on the table (nothing was seen under
    it; 12 cm in front of the extent), the search now reaches as far out as the box (x 0.78), and every
    spot offered, whatever its tier, has the whole lid on table the cameras measured."""
    ctx, tmap = _run1(monkeypatch)
    m = ctx.model
    lid_r = 0.5 * m.lid_dims[0]
    old = ContainerPose(xyz=(*flown.RUN1_SPOT, flown.RUN1_TABLE_Z), yaw=0.0)
    assert "past where it may on the table the cameras measured (x 0.64..1.15" in rlo.spot_off_table(ctx, tmap, old)
    ctx.worlds.table_extent = None  # ... and by the map alone: past where it saw the table end (2026-12-04: an
    # unseen cell refuses nothing, clear_table.UNSEEN_REFUSES)
    assert "past where it may on the table the cameras measured" in rlo.spot_off_table(ctx, tmap, old)
    ctx.worlds.table_extent = flown.RUN1_EXTENT
    x0, x1, y0, y1 = rlo.spot_zone(m, ctx.cpose, ctx.worlds, tmap)
    # it was 0.28..0.65; behind the box too since 2026-12-04 (LIBERAL_SPOTS), as far as the measured table
    assert x0 >= 0.64 + lid_r + 0.03 - 0.02 and x1 > flown.RUN1_BOX_XY[0]
    passed = rlo.SpotsPassed()
    offered = list(
        rlo.spot_candidates(ctx, tmap, flown.RUN1_TABLE_Z, flown.RUN1_Q_CLEAR, reach=lambda *a: None, passed=passed)
    )
    assert offered and offered[0][1] in ("clear", "most room")
    assert {tier for _d, tier, _s in offered} <= {"clear", "most room", "beside the box", "nearest"}
    for d, _tier, _says in offered:
        assert flown.RUN1_EXTENT[0] + lid_r + 0.03 <= d.xyz[0] <= flown.RUN1_EXTENT[1] - lid_r - 0.03
        assert flown.RUN1_EXTENT[2] + lid_r + 0.03 <= d.xyz[1] <= flown.RUN1_EXTENT[3] - lid_r - 0.03
        assert rlo.spot_off_table(ctx, tmap, d, flown.RUN1_Q_CLEAR) is None
        assert math.hypot(d.xyz[0] - old.xyz[0], d.xyz[1] - old.xyz[1]) > 0.15
    assert passed.off_table > 0  # the spots in front of the edge and on what stands were looked at, and passed over
    # where the hand reaches none of them, none is offered: the caller puts the lid back on the box
    passed = rlo.SpotsPassed()
    none = list(
        rlo.spot_candidates(ctx, tmap, flown.RUN1_TABLE_Z, flown.RUN1_Q_CLEAR, reach=lambda *a: "no IK", passed=passed)
    )
    assert none == [] and passed.unreachable > 0 and "the hand does not reach" in passed.says()


def test_on_flatbots_bare_arm_run_1s_lid_goes_to_a_spot_on_the_measured_table_or_back_on_the_box(monkeypatch, capsys):
    """The same, with flatbot's arm (its URDF, the joints the carry began at): the first spot the hand
    reaches — straight down, else leaning — is on the table the wrist measured, or there is none and
    the lid goes back on the box. Which, and where, is printed for the record.

    The BARE arm: its kinematics and joint limits alone. The chair and its user are not in it (the
    chain has no body model, and approach.body_check is off), nor the counter's keep-out under the
    edges that run's maps showed (two boxes in force then: its counter_edges rows) — the test data
    holds neither flatbot's body layers nor its planner. On the robot both are in force for the hover
    and the line down (kinematics.body_refusal; the same day's 16:43 run was refused by exactly that
    check, "arm_half_arm_1_link 0 mm into person/lap"), so the spot printed here is where the arm's
    own reach puts the lid, not a spot the robot's checks are known to pass: there it may be passed
    over for another, or the lid put back on the box."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import ArmChain

    chain = ArmChain(root="arm_mount", path=flatbot_urdf())
    ctx, tmap = _run1(monkeypatch, chain)
    monkeypatch.setattr(approach, "body_check", lambda: None, raising=False)
    passed = rlo.SpotsPassed()
    got = next(rlo.spot_candidates(ctx, tmap, flown.RUN1_TABLE_Z, flown.RUN1_Q_CLEAR, passed=passed), None)
    with capsys.disabled():
        sys.stdout.write(
            "\nrun 1 replayed on flatbot's BARE arm (its URDF; no chair and user body, no counter keep-out): %s (%s)\n"
            % (
                "no spot the hand reaches on the measured table: the lid goes back on the box"
                if got is None
                else "the lid goes to [%.2f, %.2f] (%s; lean %.0f deg)"
                % (got[0].xyz[0], got[0].xyz[1], got[1], rlo._spot_lean(got[0])),
                passed.says(),
            )
        )
    if got is not None:
        assert rlo.spot_off_table(ctx, tmap, got[0], flown.RUN1_Q_CLEAR) is None
        assert got[0].xyz[0] >= flown.RUN1_EXTENT[0] + 0.5 * ctx.model.lid_dims[0] + 0.03


def test_a_box_inside_the_bench_s_reach_band_is_searched_round_as_before():
    """spot_zone for a box the straight-down hand's band holds (press_demo.DROP_X_M, x 0.28..0.65) on a
    table measured all round: the zone clear_lid_drops searched, the same lattice — so a bench run's
    spots are the spots it had."""
    from box_opening.tasks import press_demo as pd

    m = ContainerModel.load(PINK)
    cpose = ContainerPose(xyz=(0.45, -0.25, 0.0), yaw=0.0)
    bare = _standing_ring((0.45, -0.25), 5.0, 6.0)
    x0, x1, y0, y1 = rlo.spot_zone(m, cpose, SimpleNamespace(table_extent=None), bare)
    reach = pd.lid_place_min_clear(m) + 0.20
    # behind the box too since 2026-12-04 (LIBERAL_SPOTS: as far as its reach ring; it was DROP_X_M's 0.65)
    assert (x0, x1) == pytest.approx((pd.DROP_X_M[0], 0.45 + reach)) and y1 == pytest.approx(-0.25 + reach)
    assert ((x0 - pd.DROP_X_M[0]) / 0.02) % 1.0 == pytest.approx(0.0, abs=1e-6)
    assert (((y0 - (-0.25 - pd.CLEAR_SPOTS_Y_M)) / 0.02 + 0.5) % 1.0) - 0.5 == pytest.approx(0.0, abs=1e-6)
    # a box past the band: as far out as the box itself, on the table the fix measured
    far = ContainerPose(xyz=(0.78, -0.13, 0.0), yaw=0.0)
    bare = _standing_ring((0.78, -0.13), 5.0, 6.0)
    zone = rlo.spot_zone(m, far, SimpleNamespace(table_extent=(0.64, 1.15, -0.64, 0.21)), bare)
    assert (
        zone[0] >= 0.64 + 0.0525 + 0.03 - 0.02 and zone[1] == pytest.approx(1.15 - 0.0825) and zone[3] <= 0.21 - 0.0825
    )


def test_the_table_the_set_down_goes_by_is_the_cameras_moved_by_where_the_fingers_hold_the_lid(monkeypatch, capsys):
    """2026-11-17 16:40: the wrist's fix had the lid's top at 0.2938 and the table at 0.2046 (89 mm
    under it); the press met the lid 45 mm over the cameras' top, and the knob was gripped with the pads
    at 0.3465. The cameras' heights were ~5 cm low at the box, the table's with them, and the set-down's
    plan stood that far under the table. The table is as far under the lid's top as the cameras saw it,
    the top where the fingers hold it: 0.2593, 55 mm over the cameras'. (11-13 01:52 and 01:53: 46 and
    54 mm.) No grip, a rough fix, or a difference past TOUCH_TABLE_MAX_M: the cameras' table."""
    from box_opening.runtime import approach

    monkeypatch.setattr(approach, "_chain", lambda: _Z())
    grip = [0.3465 + dp.DOWN_CONTACT_TOOL[2]] + [0.0] * 6  # the pads at 0.3465
    fix = SimpleNamespace(top_xyz=(0.756, -0.1165, flown.RUN1_FIX_TOP_Z), table_z_scene=flown.RUN1_TABLE_Z)
    ctx = SimpleNamespace(lid_lifted=None)
    z, moved = rlo.setdown_table_z(ctx, flown.RUN1_TABLE_Z, fix, grip)
    assert z == pytest.approx(0.3465 + rlo.GRIP_BELOW_LID_M - (flown.RUN1_FIX_TOP_Z - flown.RUN1_TABLE_Z))
    assert moved == pytest.approx(0.0547, abs=2e-4) and z == pytest.approx(0.2593, abs=2e-4)
    # the lift's own grip, once the lid is in the fingers
    ctx.lid_lifted = SimpleNamespace(q_grip=grip)
    assert rlo.setdown_table_z(ctx, flown.RUN1_TABLE_Z, fix) == (pytest.approx(z), pytest.approx(moved))
    # nothing to go by: the cameras' own
    ctx.lid_lifted = None
    assert rlo.setdown_table_z(ctx, flown.RUN1_TABLE_Z, fix) == (flown.RUN1_TABLE_Z, None)
    assert rlo.setdown_table_z(ctx, flown.RUN1_TABLE_Z, None, grip) == (flown.RUN1_TABLE_Z, None)
    rough = SimpleNamespace(top_xyz=fix.top_xyz, table_z_scene=fix.table_z_scene, rough=True)
    assert rlo.setdown_table_z(ctx, flown.RUN1_TABLE_Z, rough, grip) == (flown.RUN1_TABLE_Z, None)
    way_off = SimpleNamespace(top_xyz=(0.0, 0.0, flown.RUN1_FIX_TOP_Z - 0.04), table_z_scene=flown.RUN1_TABLE_Z)
    capsys.readouterr()
    assert rlo.setdown_table_z(ctx, flown.RUN1_TABLE_Z, way_off, grip) == (flown.RUN1_TABLE_Z, None)
    assert "95 mm from where the cameras' table and the box's height put it (more than 80)" in capsys.readouterr().out


def _flown(name, watch):
    """One recorded set-down (setdown_flown.SETDOWNS_FLOWN) fed to `watch(chain, client, plan, arm, end)`'s
    watch as the client fed it: the trajectory sent, then each kept sample of the feedback in order.
    Returns (the watch, the fraction it stopped the descent at or None)."""
    rec = flown.SETDOWNS_FLOWN[name]
    traj = SimpleNamespace(
        points=[
            SimpleNamespace(
                positions=[z + dp.DOWN_CONTACT_TOOL[2]] + [0.0] * 6,
                time_from_start=SimpleNamespace(sec=int(t), nanosec=int(round((t - int(t)) * 1e9))),
            )
            for t, z in rec["traj"]
        ]
    )
    info = {"sent_at": 0.0, "sent_traj": traj, "feedback_q": []}
    client = SimpleNamespace(last_execution=info)
    det = watch(_Z(), client, rec["plan"], rec["plan"] + rlo.SETDOWN_WATCH_M, rec["end"])
    stopped = None
    for t, frac, z in rec["fed"]:
        info["feedback_q"].append((t, frac, [z + dp.DOWN_CONTACT_TOOL[2]] + [0.0] * 6, None))
        if det(frac) and stopped is None:
            stopped = frac
    return det, stopped


@pytest.mark.parametrize("name", sorted(flown.SETDOWNS_FLOWN))
def test_the_three_contacts_recorded_as_the_slow_stretch_began_are_not_taken_for_the_table(name):
    """2026-11-13 01:52, 01:53 and 11-17 16:40: the set-down's watch reported "the lid met the table"
    62.3-64.2 mm over the plan, 74-165 ms after it armed, each time — the last with the lid over the
    floor. Their flights replayed (the pads' height, reference and measured): the watch as it was
    (PressContact, armed where the slow stretch begins, judging from its first sample) meets the same
    contact the run recorded, from the arm catching up with its reference as that slows; the set-down's
    own watch (SetdownContact) judges nothing while the arm settles, takes nothing in the record for the
    table, stops nothing, and would not have opened the fingers."""
    from box_opening.tasks.press_contact import PressContact

    old, stopped = _flown(
        name, lambda chain, client, plan, arm, end: PressContact(chain, client, plan, arm, 0.0, end, final=True)
    )
    above_mm, at_s = flown.SETDOWNS_FLOWN[name]["old"]
    assert old.contact is not None and old.how == "fast"
    assert 1000 * (old.contact[1] - old.top_z) == pytest.approx(above_mm, abs=0.3)
    assert old.contact[0] == pytest.approx(at_s, abs=0.005) and 0.07 < old.contact[0] - old.armed_t < 0.17
    new, stopped = _flown(name, rlo.SetdownContact)
    assert new.armed_t == pytest.approx(old.armed_t) and new.samples == old.samples  # the same samples, watched
    assert new.contact is None and new.early == [] and stopped is None and new.f_stop is None
    assert not new.credible() and new.refusal()[0] == "never"
    rec = new.record()
    assert (rec["watched"], rec["met"], rec["credible"], rec["verdict"]) == (True, False, False, "never")


def _descent(
    table=None,
    catch_up=0.0,
    bump=None,
    top=0.20,
    noise=0.0002,
    seed=0,
    under=0.009,
    rate=None,
    delay=0.0,
    polled=True,
    chain=None,
    slow_q=False,
    sinks=0.0,
    firm=None,
    told=None,
):
    """A set-down's last stretch flown over a table: the reference's pads from 12 cm over where the plan
    has the lid meet the table (`top`) to SETDOWN_PAST_M under it, fast (135 mm/s) to where the slow
    stretch begins and at 55 mm/s from there, as flown 2026-11-17; the pads measured `under` it (9 mm), coming
    up on it by `catch_up` (m) over the 0.35 s after the slow stretch begins (the arm catching up) — or, with
    `rate` (m/s), at that pace from `delay` s after it begins until all of `catch_up` has come (the recorded
    flights' own: _flown_lag) —, held up by a table at `table` (the pads' height there; None: none), and by
    `bump`: (the pads' height it begins at, how far it lifts them, for how many mm of the reference).
    `sinks`: what stands at `table` yields — the pads sink that part of the way their free path goes under
    its top (0: rigid, a table; 0.5: a bag, a hand) — down to `firm` (the pads' height it gives no further
    at; None: nowhere). `told` (a dict) is told of the flight: "touch_ref", the reference's pads where the
    measured ones first met what stands at `table`; "free", where the pads would stand at the flight's last
    sample with nothing under them (what stands at `table` is pushed down `sinks` of the way from its top
    to there, the hand's spring deflected by the rest).
    `polled` False: the client keeps the flight's feedback and the watch is not polled while it flies
    (something the execution hosted), then reads it once it is over (read_rest). `chain`: the kinematics
    it measures by (None: test_press_contact's, joint 1 the tool's height); `slow_q` True: the watch is told
    the joints the slow stretch begins at, as watch_setdown tells it. Returns (the watch, the fraction it
    stopped at or None, the reference's pads there)."""
    import test_press_contact as tpc

    arm, end = top + rlo.SETDOWN_SLOW_M, top - rlo.SETDOWN_PAST_M
    fast = np.arange(top + 0.12, arm, -0.135 * 0.01)
    slow = np.arange(arm, end, -0.055 * 0.01)
    z = np.concatenate([fast, slow, [end]])
    t_slow = 0.02 + len(fast) * 0.01
    rng = np.random.default_rng(seed)
    client = SimpleNamespace(last_execution=None)
    det = rlo.SetdownContact(
        chain or tpc._Chain(), client, top, arm, end, slow_q=[arm - tpc.PAD] + [0.0] * 6 if slow_q else None
    )

    def measured(t, zr):
        since = t - t_slow - delay
        came_up = catch_up * min(max(since / 0.35, 0.0), 1.0) if rate is None else min(max(rate * since, 0.0), catch_up)
        free = zr - under + came_up + float(rng.normal(0.0, noise))
        if bump is not None and bump[0] - bump[2] < zr <= bump[0]:
            free += bump[1] * min((bump[0] - zr) / 0.004, 1.0)
        if told is not None:
            told["free"] = free
        if table is None or free >= table:
            return free
        if told is not None:
            told.setdefault("touch_ref", zr)
        sunk = table - sinks * (table - free)
        return sunk if firm is None else max(sunk, firm)

    stopped, info = tpc._fly(det if polled else (lambda frac: False), client, z, 0.01, measured)
    if not polled:
        det.read_rest()
    z_stop = (
        None
        if stopped is None
        else float(np.interp(stopped * (0.02 + (len(z) - 1) * 0.01), 0.02 + np.arange(len(z)) * 0.01, z))
    )
    return det, stopped, z_stop


def _flown_lag(name):
    """How one recorded set-down's pads lagged their reference (setdown_flown.SETDOWNS_FLOWN[name], the
    three flown with the watch): (the most they stood under it, m; how far they had come up on it by the
    cut, m; how fast they were still coming up there, m/s, over the record's last 0.1 s; how long after
    the slow stretch began they stood lowest, s)."""
    rec = flown.SETDOWNS_FLOWN[name]
    tt, tz = (np.array(v, float) for v in zip(*rec["traj"], strict=True))
    fed = np.array(rec["fed"], float)
    gap = fed[:, 2] - np.interp(fed[:, 1] * tt[-1], tt, tz)
    slow = int(np.argmax(np.interp(fed[:, 1] * tt[-1], tt, tz) <= rec["plan"] + rlo.SETDOWN_SLOW_M))
    low = slow + int(np.argmin(gap[slow:]))
    last = fed[:, 0] >= fed[-1, 0] - 0.1
    rate = float(np.polyfit(fed[last, 0], gap[last], 1)[0])
    return -float(gap.min()), float(gap[-1] - gap[low]), rate, float(fed[low, 0] - fed[slow, 0])


def test_the_arm_catching_up_as_the_slow_stretch_begins_is_not_the_table_and_the_table_under_it_is():
    """The pads come up 5 mm on the reference in the 0.35 s after the slow stretch begins (17-22 mm/s:
    2026-11-17's), nothing under the lid: nothing is met, the touch flies to its end 8 mm under the plan,
    and the lid may not be let go. The same with a table where the lid meets it 13 mm over the plan (the
    mean of the 19 set-downs flown to their end): met there, the descent stopped within a few millimetres
    of it, and that contact is the one the fingers open on."""
    det, stopped, _z = _descent(catch_up=0.005)
    assert stopped is None and det.contact is None and det.early == [] and not det.credible()
    assert det.refusal() == (
        "never",
        "the touch ended 8 mm under where the plan has the lid meet the table and the arm felt no table",
    )
    det, stopped, z_stop = _descent(table=0.20 + 0.013, catch_up=0.005)
    assert stopped is not None and det.credible() and det.verdict is None and det.refusal() is None
    assert det.contact[1] == pytest.approx(0.213, abs=0.002) and det.how == "fast"
    assert 0.213 - 0.009 - 0.012 < z_stop < 0.213 + 0.009  # the reference stopped as the rise was seen
    rec = det.record()
    assert rec["credible"] and rec["met"] and rec["cut"] and rec["above_top_mm"] == pytest.approx(13.0, abs=2.0)
    assert (rec["settle_s"], rec["credible_above_mm"], rec["held_mm"], rec["early"]) == (0.6, 35.0, 15.0, [])
    assert (rec["stall_mm"], rec["free_mm"]) == ([12.0, 2.0], [10.0, 1.5])
    assert rec["began_above_mm"] == pytest.approx(13.0, abs=2.0)  # the pads came freely down to the table


@pytest.mark.parametrize("table_mm", [0, 5, 10, 13, 20, 26])
def test_a_rise_well_above_the_table_is_not_the_table_and_the_descent_goes_on_to_it(table_mm):
    """After the settle, with the reference 43 mm over where the plan has the lid meet the table (the pads,
    4 mm under it by then, more than SETDOWN_CREDIBLE_M over the plan), the pads come up 5 mm on the
    reference and fall back: a rise the press's rule takes for a contact. It is not the table: noted
    (`early`), the watch settles again, the descent goes on, slowly — and the table is the table, wherever
    in the recorded range it stands (the 19 set-downs flown onto one: -0.4..+26 mm over the plan, mean +13).

    The lag is the flown ones' (the pads 9 mm under the reference, coming up 5 mm as the slow stretch
    begins). Review 2026-11-17: while the watch settles again its rules are blind for 33 mm of the descent,
    +40 down to +7 mm over the plan; a table there (+10, +13, +20, +26) is seen only as the pads held up,
    which was counted from the least gap since the watch ARMED and dated to that sample: "something held
    the lid up 69 mm over where the plan has it meet the table", the lid carried back to the box from a
    table it stood on. (This test passed with the pads 2 mm under the reference and no catching up.)"""
    table = 0.20 + table_mm / 1000.0
    det, stopped, z_stop = _descent(table=table, bump=(0.243, 0.005, 0.012), catch_up=0.005)
    assert stopped is not None and det.credible() and det.verdict is None and det.refusal() is None
    assert det.contact[1] == pytest.approx(table, abs=0.002)
    assert len(det.early) == 1 and det.early[0][1] == pytest.approx(0.239, abs=0.003)
    rec = det.record()
    assert rec["early"][0][1] == pytest.approx(39.0, abs=3.0) and rec["early"][0][2] == "fast"
    assert rec["above_top_mm"] == pytest.approx(table_mm, abs=2.0) and rec["credible"] is True and rec["cut"]
    # seen as the pads stalled where the watch still settled again (blind), by a rise where it had settled
    assert det.how == ("held" if table_mm >= 10 else "fast")
    # ... where the pads last came freely down before it is the table too: the rise above the band fell back
    assert rec["began_above_mm"] == pytest.approx(table_mm, abs=2.0)
    # ... and stopped no more than SETDOWN_STALL_REF_M past where the pads met it (4 mm under the
    # reference), never at the touch's end
    assert table + 0.004 - z_stop < rlo.SETDOWN_STALL_REF_M + 0.001 and z_stop > 0.20 - rlo.SETDOWN_PAST_M + 0.002


def test_a_rise_well_above_the_table_with_no_table_under_it_is_not_let_go_on():
    """The same rise, and nothing under the lid: the touch flies to its end, nothing is met, and the early
    rise is said in why the lid is not let go."""
    det, stopped, _z = _descent(bump=(0.243, 0.005, 0.012), catch_up=0.005)
    assert stopped is None and not det.credible() and len(det.early) == 1 and det.verdict is None
    assert det.refusal()[0] == "never"
    assert "rises +" in det.refusal()[1] and "were not taken for the table" in det.refusal()[1]


@pytest.mark.parametrize("name", sorted(flown.SETDOWNS_FLOWN))
@pytest.mark.parametrize("table_mm", [None, 0, 13, 26])
def test_with_each_recorded_flights_own_lag_caught_up_all_the_way_the_table_is_the_table(name, table_mm):
    """The three flights recorded with the watch were cut 0.27-0.33 s after the slow stretch began, the
    pads still coming up on the reference: how far the catching up goes is not on record. Here each one's
    own lag (the most its pads stood under the reference: 8.6, 8.5 and 13.8 mm; its pace at the cut: 29,
    18 and 26 mm/s; from where it stood lowest) caught up ALL the way, to no lag at all. In free air
    nothing is met and nothing stopped. Over a table 0, 13 or 26 mm over the plan the lid is let go on it,
    at its height. With 2026-11-17's 13.8 mm the "held up" count, made from the least gap since the watch
    armed, stood 1.2 mm short of SETDOWN_HELD_M once the arm had caught up, fired on the table's first
    millimetres before the rise rule could, and dated the contact to where the watch armed: "held 66 mm
    over the plan" (review 2026-11-17: "the same with no early rise once the catch-up reaches 13 mm")."""
    under, risen, rate, low_at = _flown_lag(name)
    assert 0.0075 < under < 0.0145 and 0.0035 < risen < 0.0065 and 0.015 < rate < 0.032 and low_at < 0.1
    table = None if table_mm is None else 0.20 + table_mm / 1000.0
    det, stopped, z_stop = _descent(table=table, under=under, catch_up=under, rate=rate, delay=low_at)
    if table is None:
        assert stopped is None and det.contact is None and det.verdict is None and not det.credible()
        assert det.refusal()[0] == "never"
        return
    assert stopped is not None and det.credible() and det.refusal() is None
    assert det.contact[1] == pytest.approx(table, abs=0.002) and det.record()["above_top_mm"] == pytest.approx(
        table_mm, abs=2.0
    )
    assert table - z_stop < 0.008  # the reference stopped as the rise was seen: a few millimetres past the table


@pytest.mark.parametrize("table_mm", [0, 13, 26])
def test_a_catching_up_that_outlasts_the_settle_is_not_the_table_and_the_table_after_it_is(table_mm):
    """2026-11-17's lag once more (the pads 13.8 mm under the reference, coming up 26 mm/s), the catching
    up beginning 0.25 s after the slow stretch does: still under way when the settle ends, 0.6 s in. What
    rises after that is met as a rise that began with the pads more than SETDOWN_CREDIBLE_M over the plan
    (where the catching up began): not the table, noted, the watch settles again — and the table under
    it, met while it does, is the table: the catching up is over 37 mm over the plan and the pads come
    freely down the 11 mm and more from there to it. It was "something held the lid up" at the height the
    watch armed at: all 13.8 mm of the catching up counted toward SETDOWN_HELD_M."""
    under, _risen, rate, _low_at = _flown_lag("20261117-164059")
    table = 0.20 + table_mm / 1000.0
    det, stopped, z_stop = _descent(table=table, under=under, catch_up=under, rate=rate, delay=0.25)
    assert len(det.early) == 1 and det.early[0][1] == pytest.approx(0.20 + 0.0525, abs=0.004)  # where it began
    assert stopped is not None and det.credible() and det.verdict is None
    assert det.contact[1] == pytest.approx(table, abs=0.002)
    assert det.record()["began_above_mm"] == pytest.approx(table_mm, abs=2.0)
    assert table - z_stop < rlo.SETDOWN_STALL_REF_M + 0.001
    # and in free air: nothing met, the lid not let go
    det, stopped, _z = _descent(under=under, catch_up=under, rate=rate, delay=0.25)
    assert stopped is None and not det.credible() and det.refusal()[0] == "never" and len(det.early) == 1


def test_something_holding_the_lid_up_above_where_the_table_can_be_stops_the_descent_and_is_not_let_go_on():
    """The pads stop 60 mm over where the plan has the lid meet the table, as the arm still settles, and
    the reference goes on: 12 mm of it (SETDOWN_STALL_REF_M) with the pads no lower and whatever holds the
    lid up is no catching up. Above SETDOWN_CREDIBLE_M it is not the table: the descent is stopped there
    (the spring pressing no harder), and the lid is not let go on it. The table itself met that early — 30
    mm over the plan, inside the band — is the table."""
    det, stopped, z_stop = _descent(table=0.26)
    assert stopped is not None and det.verdict == "held" and not det.credible() and det.how == "held"
    # 10 mm of the reference on (the pads may come down 2 of the 12) and three samples, no more
    assert 0.26 + 0.009 - 0.0125 < z_stop < 0.26 + 0.009 - 0.0095
    verdict, why = det.refusal()
    assert verdict == "held" and "something held the lid up 60 mm over where the plan has it meet the table" in why
    assert det.record()["credible"] is False and det.record()["verdict"] == "held"
    det, stopped, _z = _descent(table=0.23)
    assert stopped is not None and det.credible() and det.contact[1] == pytest.approx(0.23, abs=0.002)
    # with the arm catching up as flown (5 mm of it before the pads are held): the height said is where the
    # pads STAND held, not where the gap was least (where the watch armed: it said "69 mm")
    det, stopped, z_stop = _descent(table=0.26, catch_up=0.005)
    assert stopped is not None and det.verdict == "held" and not det.credible()
    assert "something held the lid up 60 mm over where the plan has it meet the table" in det.refusal()[1]
    assert det.record()["above_top_mm"] == pytest.approx(60.0, abs=1.0)


@pytest.mark.parametrize("thing_mm", [40, 45, 50])
def test_a_rise_above_the_band_that_goes_on_is_something_holding_the_lid_up_and_stops_the_descent(thing_mm):
    """Something stands 40-50 mm over where the plan has the lid meet the table: met as a rise once the
    watch has settled, above SETDOWN_CREDIBLE_M, so not the table — noted, and the watch settles again.
    But the pads stand on it: SETDOWN_STALL_REF_M of the reference's descent with the pads no lower and
    it is the lid held up. The descent stops there — the reference no further past where the pads met the
    thing than that — the lid is not let go, and the height said is the thing's. (At 50 mm the pads meet
    it while the watch still settles, and they have stalled before a rise rule is asked.)"""
    thing = 0.20 + thing_mm / 1000.0
    det, stopped, z_stop = _descent(table=thing, catch_up=0.005)
    assert stopped is not None and det.verdict == "held" and not det.credible() and det.how == "held"
    assert [how for _t, _z, how, _seen in det.early] == ([] if thing_mm == 50 else ["fast"])
    assert all(z == pytest.approx(thing, abs=0.002) for _t, z, _how, _seen in det.early)
    assert det.contact[1] == pytest.approx(thing, abs=0.002)
    assert "something held the lid up %d mm over where the plan has it meet the table" % thing_mm in det.refusal()[1]
    assert thing + 0.004 - z_stop < rlo.SETDOWN_STALL_REF_M + 0.001  # the pads met it 4 mm under the reference


def test_what_the_pads_came_up_by_while_the_watch_settled_is_not_counted_once_it_has_settled():
    """The arm catches up 14.7 mm while the watch settles — 0.3 mm short of SETDOWN_HELD_M — and, flying
    on, the pads come up one millimetre more with the reference 25 mm over the plan (too little and too
    slow for either rise rule; the gap wanders that much in free air). Nothing holds the lid up: "held
    up" is counted from where the pads last came freely down — after the catching up, which is over by
    then. Counted from the least gap since the watch armed and dated where the pads stand, that
    millimetre read as the lid held up 27 mm over the plan — inside the band, so "the table", and the
    fingers would have opened in free air. The table under it is still the table."""
    det, stopped, _z = _descent(catch_up=0.0147, bump=(0.225, 0.001, 0.040))
    assert stopped is None and det.contact is None and det.verdict is None and det.early == []
    assert not det.credible() and det.refusal()[0] == "never"
    det, stopped, _z = _descent(table=0.213, catch_up=0.0147, bump=(0.225, 0.001, 0.040))
    assert stopped is not None and det.credible() and det.contact[1] == pytest.approx(0.213, abs=0.002)
    assert det.how == "fast"


def test_a_catching_up_of_the_whole_held_height_inside_the_settle_stops_the_descent_and_lets_nothing_go():
    """What the watch cannot tell apart, said plainly: pads that come up on the reference by all of
    SETDOWN_HELD_M while the watch still settles read as held up, whether a table does it or the arm's
    own catching up. 14 mm of it in free air is nothing; 15.5 mm stops the descent in free air, well
    above the band, and the lid goes back on the box — never let go. The recorded flights had come up
    3.8-6.0 mm by their cut, from 8.5-13.8 mm under the reference."""
    det, stopped, _z = _descent(catch_up=0.014)
    assert stopped is None and det.contact is None and det.verdict is None
    det, stopped, z_stop = _descent(catch_up=0.0155)
    assert stopped is not None and det.verdict == "held" and not det.credible()
    assert det.contact[1] > 0.20 + rlo.SETDOWN_CREDIBLE_M and z_stop > 0.20 + rlo.SETDOWN_CREDIBLE_M


# ---- one thing holds the lid up from where the pads last came freely down (second review 2026-11-17) ------


def _lags():
    """The lags the yielding and rigid things are flown with: the tests' own (the pads 9 mm under the
    reference, 5 mm caught up in 0.35 s), and each recorded flight's (setdown_flown.SETDOWNS_FLOWN: 8.6,
    8.5 and 13.8 mm under, at its own pace from where it stood lowest) caught up all the way. As
    _descent's keywords."""
    own = [dict(under=0.009, catch_up=0.005)]
    for name in sorted(flown.SETDOWNS_FLOWN):
        under, _risen, rate, low_at = _flown_lag(name)
        own.append(dict(under=under, catch_up=under, rate=rate, delay=low_at))
    return own


@pytest.mark.parametrize("thing_mm", [40, 48, 56])
@pytest.mark.parametrize("sinks", [0.2, 0.35, 0.5, 0.65])
def test_something_that_yields_first_met_above_where_the_table_can_be_is_never_the_table(sinks, thing_mm):
    """A bag, a cloth, a hand 40-56 mm over where the plan has the lid meet the table: the pads sink a
    fifth to two thirds of the way their free path goes under its top, so the gap goes on rising and the
    pads go on coming down, into the band. Second review 2026-11-17: the rise was noted "not the table",
    the watch settled again, the "held up" count began afresh where that settle ended and the contact was
    dated where the pads stood by then — inside the band: "the lid met the table", the fingers opened on
    it (met at +48, the pads sinking half-way: let go at +30, the reference 37 mm past the first touch;
    at +56, two thirds: after 67 mm). What holds the pads up is one thing from where they last came
    freely down, however far they have sunk into it: met above the band it is never the table. The
    descent stops with the hand's spring no more than SETDOWN_HELD_M and three samples deflected, the lid
    is not let go, and the words say where it was met — with the tests' lag and with each recorded
    flight's own (where the arm was still catching up as the pads met it, that is one rise with the
    catching up, begun higher still)."""
    thing = 0.20 + thing_mm / 1000.0
    for lag in _lags():
        told = {}
        det, stopped, _z = _descent(table=thing, sinks=sinks, told=told, **lag)
        assert stopped is not None and det.verdict == "held" and not det.credible(), lag
        assert det.how == "risen" and len(det.early) <= 1  # one thing: noted once at most, then held up by it
        rec = det.record()
        assert rec["verdict"] == "held" and rec["credible"] is False and rec["met"] is True
        # where the pads last came freely down: its top (the first millimetre of a rise is not yet one), or
        # higher; where they stand as the descent stops: on it, or sunk into it
        assert rec["began_above_mm"] > max(thing_mm - 3.0, 1000 * rlo.SETDOWN_CREDIBLE_M), lag
        assert rec["above_top_mm"] < thing_mm + 0.5, lag
        why = det.refusal()[1]
        assert "that is not the table, and the descent was stopped there" in why
        stands, began = 1000 * (det.contact[1] - 0.20), 1000 * (det.began[1] - 0.20)
        if stands > 1000 * rlo.SETDOWN_CREDIBLE_M:
            assert "something held the lid up %.0f mm over where the plan has it meet" % stands in why
        else:  # sunk to inside the band: said with where it was met
            assert "something met %.0f mm over where the plan has the lid meet the table" % began in why
            assert "still held it up, %.0f mm over it" % stands in why
        assert (1.0 - sinks) * (thing - told["free"]) < rlo.SETDOWN_HELD_M + 0.003, lag


def test_something_that_yields_and_then_gives_no_further_inside_the_band_is_still_not_the_table():
    """The same, and what yields gives no further once the pads have sunk to 30 mm over the plan (a bag
    with something in it): they stop there, inside the band, where a table could be. They have not come
    freely down since they met it 40 mm over the plan: it is that, not the table, whichever of the rules
    sees them held up."""
    det, stopped, z_stop = _descent(table=0.240, sinks=0.65, firm=0.230, catch_up=0.005)
    assert stopped is not None and det.verdict == "held" and not det.credible()
    assert det.how in ("held", "risen") and det.contact[1] == pytest.approx(0.230, abs=0.001)
    rec = det.record()
    assert rec["began_above_mm"] == pytest.approx(40.0, abs=3.0) and rec["above_top_mm"] == pytest.approx(30.0, abs=1.0)
    assert z_stop > 0.20 + 0.010  # stopped on it: the reference never came down to the plan's table
    assert det.refusal()[1].startswith(
        "something met %.0f mm over where the plan has the lid meet the table (more than 35) still held it up, 30 mm "
        "over it: that is not the table" % rec["began_above_mm"]
    )


def test_a_rise_that_goes_on_is_noted_once_and_where_it_began(monkeypatch):
    """What the `early` rows say of one thing that goes on holding the lid up. With a settle of 0.1 s the
    fast rule sees the same rise twice before the gap has risen SETDOWN_HELD_M (something met 56 mm over
    the plan, the pads sinking half-way): one thing, noted once. And with one of 1.0 s the first rule to
    see something met 48 mm over the plan (the pads sinking seven tenths of the way) is asked once they
    have sunk to inside the band, and dates its rise there: the note says where the pads last came
    freely down, 46-48 mm over the plan, not a height inside the band that "was not taken for the table"
    (nor, of a rise whose rule has it above the band, wherever in it the rule's own window began)."""
    monkeypatch.setattr(rlo, "SETDOWN_SETTLE_S", 0.1)
    det, stopped, _z = _descent(table=0.256, sinks=0.5)
    assert stopped is not None and det.verdict == "held" and det.how == "risen"
    assert [how for _t, _z, how, _seen in det.early] == ["fast"]
    assert det.early[0][1] == pytest.approx(0.256, abs=0.002)
    monkeypatch.setattr(rlo, "SETDOWN_SETTLE_S", 1.0)
    det, stopped, _z = _descent(table=0.248, sinks=0.7)
    assert stopped is not None and det.verdict == "held" and det.how == "risen"
    assert [how for _t, _z, how, _seen in det.early] == ["fast"]
    assert det.early[0][1] == pytest.approx(0.247, abs=0.0015) and det.early[0][3] - det.early[0][0] > 0.5
    assert (
        "(rises +%.0f mm over it were not taken for the table)" % (1000 * (det.early[0][1] - 0.20)) in det.refusal()[1]
    )


_RIGID_LAGS = {
    "the tests' lag": dict(under=0.009, catch_up=0.005),
    "2026-11-13's, not yet caught up": dict(under=0.0085, catch_up=0.0),
    "2026-11-17's, not yet caught up": dict(under=0.0138, catch_up=0.0),
    "2026-11-17's, caught up as at its cut": dict(under=0.0138, catch_up=0.006),
}


@pytest.mark.parametrize("lag", list(_RIGID_LAGS.values()), ids=list(_RIGID_LAGS))
@pytest.mark.parametrize("thing_mm", [36, 40, 44, 48, 52, 54, 60])
def test_something_rigid_above_where_the_table_can_be_is_pressed_no_further_than_the_pads_stalling_shows(thing_mm, lag):
    """Something rigid 36-60 mm over where the plan has the lid meet the table — or the table itself
    where the plan stands that far under it: setdown_table_z does not move the plan for a rough fix or
    with no grip height, and 2026-11-13's and 11-17's plans stood 46-55 mm low. Second review 2026-11-17:
    met while the watch still settled, the "held up" count was dropped just short of its 15 mm where the
    settle ended and begun again, and the reference went on up to 33 mm past the contact (54 mm over the
    plan with 11-13's lag; 32 mm at +48 with 11-17's), some 52 N, before the descent stopped. It had been
    17 mm; the owner, 2026-11-02, of ~60 N: "presses the lid down onto the table waaaaaaay too hard". The
    pads' own descent says it: they have not come down while the reference came down SETDOWN_STALL_REF_M
    (12 mm). Stopped no further past the contact than that, whatever the lag and wherever it stands, the
    lid not let go, the height said its own."""
    thing = 0.20 + thing_mm / 1000.0
    told = {}
    det, stopped, z_stop = _descent(table=thing, told=told, **lag)
    # stalled on it; or, where the arm was still catching up as the pads met it, the gap risen SETDOWN_HELD_M
    # with what it came up by: sooner still
    assert stopped is not None and det.verdict == "held" and not det.credible() and det.how in ("held", "risen")
    assert det.contact[1] == pytest.approx(thing, abs=0.002)
    assert "something held the lid up %d mm over where the plan has it meet the table" % thing_mm in det.refusal()[1]
    pressed = told["touch_ref"] - z_stop  # how far the reference went on past where the pads met it
    assert 0.007 < pressed < rlo.SETDOWN_STALL_REF_M + 0.001 < 0.017


@pytest.mark.parametrize("lag_mm", [16, 20, 24, 26])
def test_a_catching_up_of_more_than_the_held_height_is_never_the_table_in_free_air(lag_mm):
    """The pads 16-26 mm under the reference as the slow stretch begins (the most on record is 13.8) and
    coming up on it by three quarters or all of that, 18-40 mm/s from 0, 0.1 or 0.25 s after it begins:
    nothing under the lid. Second review 2026-11-17: what came up inside the settle was forgotten where it
    ended, and the rest, rising with the pads inside the band by then, was taken for the table by the
    fast rule — 24 mm at 26 mm/s from 0.1 s: "the lid met the table" 35 mm over the plan, in free air
    (before the first review's fix that one read "held"; 16 mm at 18 mm/s from 0.25 s was let go on by
    both). A catching up is one rise from where the slow stretch begins, the pads well above the band
    there: never the table, whatever its size and pace. Past SETDOWN_HELD_M of it the descent may stop
    ("held": something met above the band, wherever the pads stand by then) and the lid goes back on the
    box."""
    under = lag_mm / 1000.0
    seen = set()
    for part in (0.75, 1.0):
        for rate in (0.018, 0.026, 0.040):
            for delay in (0.0, 0.1, 0.25):
                det, stopped, z_stop = _descent(under=under, catch_up=part * under, rate=rate, delay=delay)
                assert not det.credible(), (part, rate, delay)
                assert det.verdict in (None, "held") and det.refusal()[0] in ("never", "held")
                if det.verdict == "held":
                    assert det.began[1] > 0.20 + rlo.SETDOWN_CREDIBLE_M + 0.003, (part, rate, delay)
                seen.add(det.refusal()[0])
    assert "held" in seen  # ... which is what more than SETDOWN_HELD_M of it reads as


def test_the_recorded_lag_caught_up_slower_than_on_record_is_never_the_table_however_long_it_takes():
    """How long the catching up lasts is not on record (the three flights were cut 0.27-0.33 s in, the pads
    coming up 18-29 mm/s). 2026-11-17's lag (13.8 mm under the reference), three quarters or all of it
    caught up at 10 or 14 mm/s from 0, 0.1 or 0.25 s after the slow stretch begins: still rising 0.7-1.6 s
    in, with the pads inside the band and the settle over. Nothing is under the lid. Dated by the
    rule that saw it, that rise began inside the band: "the lid met the table" 29-35 mm over the plan, in
    free air, in 20 of these 36 flights (the first work's open item: "if it outlasts 0.6 s, a false rise
    inside the 35 mm band would still open the fingers"). It is one rise from where the slow stretch
    begins, the pads 48 mm or more over the plan there: noted, never the table. (One of 9 mm/s or slower,
    0.16 mm a mm of the descent, is no faster than free air's own drift and is not told from it.)"""
    under, _risen, _rate, _low_at = _flown_lag("20261117-164059")
    band = 0.20 + rlo.SETDOWN_CREDIBLE_M
    noted = 0
    for part in (0.75, 1.0):
        for rate in (0.010, 0.014):
            for delay in (0.0, 0.1, 0.25):
                for seed in (0, 1, 2):
                    det, stopped, _z = _descent(under=under, catch_up=part * under, rate=rate, delay=delay, seed=seed)
                    case = (part, rate, delay, seed)
                    assert stopped is None and not det.credible() and det.refusal()[0] == "never", case
                    assert len(det.early) <= 1 and all(z > band + 0.010 for _t, z, _how, _seen in det.early), case
                    noted += len(det.early)
    assert noted >= 20  # the rise rules did see them: it is where they began that says what they are


def _least_descent(rows):
    """The least the pads came down in any SETDOWN_STALL_REF_M of the reference's descent over `rows`,
    (the reference's pads, the measured pads) in order: what the watch's stall rule is asked (m)."""
    least = None
    for i, (ref, pads) in enumerate(rows):
        was = next((p for r, p in reversed(rows[:i]) if r >= ref + rlo.SETDOWN_STALL_REF_M), None)
        if was is not None:
            least = was - pads if least is None else min(least, was - pads)
    return least


def test_in_no_recorded_set_down_do_the_pads_stall_before_the_table_is_felt():
    """What SETDOWN_STALL_REF_M and SETDOWN_STALL_PADS_M rest on (held up: the pads came down less than 2
    mm while the reference came down 12). The three set-downs flown with the watch, the arm catching up
    with its reference from where the slow stretch begins to the cut: the pads came down 6.9-8.3 mm in
    every 12 mm of the reference's descent (55-69 % of its pace). The 19 flown onto the table before it,
    from where the watch arms to where it stops the descent (or the touch's end): 3.9 mm or more — the
    least where the rise rules had just felt the table (10-30 14:26), 6.4 mm before any table (11-04
    12:40, its gap rising 6.7 mm in free air 50-70 mm over the plan)."""
    three = {}
    for name, rec in flown.SETDOWNS_FLOWN.items():
        tt, tz = (np.array(v, float) for v in zip(*rec["traj"], strict=True))
        rows = [(float(np.interp(frac * tt[-1], tt, tz)), z) for _t, frac, z in rec["fed"]]
        three[name] = _least_descent([(ref, z) for ref, z in rows if ref <= rec["plan"] + rlo.SETDOWN_WATCH_M])
    assert sorted(round(1000 * v, 1) for v in three.values()) == pytest.approx([6.9, 7.9, 8.3], abs=0.15)
    older = {}
    for name in flown.SETDOWNS_OLDER:
        _det, at = _older(name)
        end = -rlo.SETDOWN_PAST_M if at is None else at
        rows = [(ref, pads) for _t, ref, pads in flown.older_samples(name) if end <= ref <= rlo.SETDOWN_WATCH_M]
        older[name] = _least_descent(rows)
    assert min(older.values()) == pytest.approx(0.0039, abs=0.0002) == older["20261030-142611"]
    assert min(min(three.values()), min(older.values())) > 1.9 * rlo.SETDOWN_STALL_PADS_M


# ---- the watch that fails, and the feedback no poll read (review 2026-11-17) ------------------------------


class _Breaks:
    """test_press_contact's chain (joint 1 the tool's height) whose kinematics raise once `broken`."""

    broken = False

    def fk(self, q):
        if self.broken:
            raise RuntimeError("boom")
        return np.eye(3), np.array([0.0, 0.0, float(q[0])])


def test_a_set_down_watch_that_fails_as_it_watches_stops_the_descent_there_and_the_lid_is_not_let_go():
    """press_contact's watch of the set-down flew its planned end where it failed. A lid is let go only on
    a contact now, and a planned end is no contact: a watch that fails on the stretch it watches stops the
    descent where it failed — the reference does not go on down onto a table nothing watches for."""

    class BreaksAfter(_Breaks):
        """Sound for `calls` of its kinematics: the trajectory's heights (191 points), then some 50 samples
        of the slow stretch."""

        def __init__(self, calls):
            self.left = calls

        def fk(self, q):
            self.left -= 1
            self.broken = self.broken or self.left < 0
            return super().fk(q)

    det, stopped, z_stop = _descent(chain=BreaksAfter(100000), slow_q=True, catch_up=0.005)
    assert stopped is None and det.failed is None and det.armed_t is not None  # sound: a free descent, watched
    det, stopped, z_stop = _descent(chain=BreaksAfter(300), slow_q=True, catch_up=0.005)
    assert det.failed == "RuntimeError: boom" and det.verdict == "failed" and det.failed_when == "watching"
    assert stopped is not None and 0.20 + 0.030 < z_stop < 0.20 + rlo.SETDOWN_SLOW_M - 0.005  # where it failed
    assert not det.credible() and det.refusal() == (
        "failed",
        "the set-down's watch failed (RuntimeError: boom) and the descent was stopped there",
    )
    rec = det.record()
    assert (rec["credible"], rec["verdict"], rec["failed"]) == (False, "failed", "RuntimeError: boom")


def test_a_set_down_watch_that_fails_before_the_descent_stops_the_descent_not_the_lift_or_the_carry(capsys):
    """The watch is the stop_when of the whole one motion — the lift, the clear, the carry, the way down,
    the touch — polled from its first sample. Where it failed there (it cannot make the heights of the
    trajectory sent, on its first poll) it cancelled the flight on the spot: the lid half lifted or in
    mid-carry, and the way back from there a line nothing had checked against the box (review 2026-11-17).
    The lift and the carry fly on. The descent is what it stops: where the slow stretch begins, found in the
    trajectory sent by the joints the way down ends at (no kinematics: those are what failed). The lid is
    not let go."""
    chain = _Breaks()
    chain.broken = True
    det, stopped, z_stop = _descent(chain=chain, slow_q=True)
    assert det.failed == "RuntimeError: boom" and det.verdict == "failed" and det.failed_when == "before"
    assert det.traj is None and det.armed_t is None  # it never had the trajectory's heights, and never watched
    # not cancelled above the slow stretch: stopped where it begins, SETDOWN_SLOW_M over the plan
    assert stopped is not None and z_stop == pytest.approx(0.20 + rlo.SETDOWN_SLOW_M, abs=0.001)
    assert det.stopped_frac == pytest.approx(det.fail_from, abs=0.01)
    assert not det.credible() and det.refusal() == (
        "failed",
        "the set-down's watch failed (RuntimeError: boom) and the descent was stopped where its slow stretch begins",
    )
    assert "the descent will be stopped where its slow stretch begins; the lid will not be let go" in (
        capsys.readouterr().out
    )
    # joints further from the sent trajectory than SLOW_Q_TOL_RAD are no place in it: nothing is stopped
    det.slow_q = [v + 2 * rlo.SLOW_Q_TOL_RAD for v in det.slow_q]
    assert det._descent_from() is None


def test_a_set_down_watch_that_fails_with_no_way_to_tell_the_descent_flies_the_planned_end_and_lets_nothing_go():
    """Failed before the descent, and nothing says where that begins (no joints of the slow stretch's
    start, or a trajectory it cannot read): the flight is not cancelled where it happens to be. It flies its
    planned end, as the set-down did before it was watched, and the lid is not let go; the run says so."""
    client = SimpleNamespace(last_execution={"sent_at": 0.0, "sent_traj": object(), "feedback_q": [(0.0, 0.0, [0.0])]})
    for slow_q in (None, [0.28] + [0.0] * 6):
        det = rlo.SetdownContact(_Breaks(), client, 0.20, 0.28, 0.192, slow_q=slow_q)
        assert [det(f) for f in (0.1, 0.4, 0.9, 1.0)] == [False] * 4  # the lift, the carry, the descent: all fly
        assert det.verdict == "failed" and det.failed_when == "before" and det.fail_from is None
        assert not det.credible() and det.stopped_frac is None
        assert det.refusal() == (
            "failed",
            "the set-down's watch failed (AttributeError: 'object' object has no attribute 'points') before the "
            "descent, and where that begins was not known: the touch flew to its planned end with nothing watching "
            "for the table",
        )


def test_the_feedback_no_poll_read_is_read_once_the_flight_is_over_and_says_whether_the_lid_met_the_table():
    """client.execute polls a stop_when only once what its goal hosts has run. A watch never polled while
    the set-down flew had read nothing when the release asked it, and the run said "the set-down was not
    watched (no feedback of its last stretch)" of feedback the client had kept; a lid that stood on the
    table went back on the box (review 2026-11-17). read_rest, once the execution is over, reads what was
    kept and not read: the watch then says what ALL of the flight's samples say. Nothing is cut by it —
    the reference flew to the touch's end — and its record says how it knows."""
    det, stopped, _z = _descent(table=0.213, catch_up=0.005, polled=False)
    assert stopped is None and det.stopped_frac is None  # not polled: nothing was stopped
    assert det.credible() and det.refusal() is None and det.contact[1] == pytest.approx(0.213, abs=0.002)
    rec = det.record()
    assert rec["read_after_flight"] == rec["samples"] > 100 and rec["seen_after_flight"] is True
    assert (rec["watched"], rec["met"], rec["credible"], rec["cut"]) == (True, True, True, False)
    # over nothing: the touch ended and no table was felt, said of a flight that WAS read
    det, _stopped, _z = _descent(catch_up=0.005, polled=False)
    assert not det.credible() and det.record()["watched"] is True and det.record()["seen_after_flight"] is False
    assert det.refusal() == (
        "never",
        "the touch ended 8 mm under where the plan has the lid meet the table and the arm felt no table",
    )
    # a watch polled all the way has nothing left to read, and what it saw it saw in flight
    det, stopped, _z = _descent(table=0.213, catch_up=0.005)
    assert stopped is not None and det.read_rest() == 0 and det.record()["seen_after_flight"] is False
    assert det.record()["cut"] is True
    # ... and what another execution left with the client since is not this set-down's to read
    det.client.last_execution = {"sent_at": 9.0, "sent_traj": object(), "feedback_q": [(9.0, 0.5, [0.0])]}
    assert det.read_rest() == 0 and det.credible() and det.failed is None
    # no feedback kept at all: truly not watched
    det = rlo.SetdownContact(_Breaks(), SimpleNamespace(last_execution=None), 0.20, 0.28, 0.192)
    assert det.read_rest() == 0 and det.refusal()[1].startswith("the set-down was not watched (no feedback")
    # a watch that fails reading it: said, and the lid is not let go
    chain = _Breaks()
    det, _stopped, _z = _descent(table=0.213, chain=chain, polled=False)  # reads fine ...
    assert det.credible()
    chain.broken = True
    det, _stopped, _z = _descent(table=0.213, chain=chain, polled=False)  # ... and not
    assert (
        not det.credible()
        and det.failed_when == "after"
        and det.refusal()
        == (
            "failed",
            "the set-down's watch failed (RuntimeError: boom) reading what was kept of the flight once it was over: "
            "nothing says the lid met the table",
        )
    )


class _FeltOnceRead(_Felt):
    """A set-down's watch that no poll fed while it flew: what it felt is known only once it has read what
    the client kept (read_rest), and then it is the lid on the table."""

    def __init__(self):
        super().__init__("never")
        self.read = 0

    def read_rest(self):
        self.read += 1
        self.how = "met"
        return 87

    def record(self):
        out = super().record()
        out.update(read_after_flight=87 if self.read else 0, seen_after_flight=bool(self.read))
        if self.read:
            out["cut"] = False
        return out


def test_the_release_reads_what_the_watch_has_not_read_before_it_asks_whether_the_lid_met_the_table(
    ctx, monkeypatch, tmp_path, capsys
):
    """_release_and_home reads the rest of the flight's feedback into the watch first: a lid that met the
    table while no poll came is let go there, the run saying how it knows; it was carried back to the box
    as "not watched"."""
    watch = _FeltOnceRead()
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], setdown=watch)
    assert watch.read == 1 and code == 0 and rec.events[-3:] == HOME and "lid:back-up" not in rec.events
    (sd,) = (r for r in rows if r["leg"] == "reach_setdown")
    assert sd["credible"] is True and sd["contact"]["seen_after_flight"] is True
    assert (
        "SET-DOWN CONTACT: the lid met the table +12 mm from where the plan put it; a cut would have ended the "
        "touch 20 mm short of its planned end (seen only in the feedback read once the flight was over: nothing "
        "was cut)"
    ) in capsys.readouterr().out


# ---- the set-down hosts no planning (review 2026-11-17) ---------------------------------------------------


@pytest.mark.parametrize("one_motion", [True, False], ids=["the spot chosen ahead", "the spot chosen after the lift"])
def test_the_set_down_hosts_no_planning_home_is_planned_before_it_or_while_the_retreat_flies(
    ctx, monkeypatch, tmp_path, one_motion
):
    """The client runs what an execution hosts before it first polls that execution's stop_when
    (client.execute), so the package hosts nothing on the press's stroke (reach_press.fly_way_in). The
    set-down's execution carries the watch that stops the descent where the lid meets the table. With the
    spot chosen after the lift (choose_and_carry) it hosted the home plan: for as long as that took the
    watch saw nothing — the reference going on to the touch's end, 8 mm under the plan, onto a table it had
    met — and a plan that outlasted the flight left it never polled (review 2026-11-17). Neither way of
    setting the lid down hosts anything now. Home after it: planned with the carry while the hand came
    down to the knob (the spot chosen ahead), or while the retreat flies, from where it ends, and flown
    from there with no plan at rest."""
    hosted = _hosting(ctx, monkeypatch)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], one_motion=one_motion)
    assert code == 0
    flown_ = [tuple(names) for names, gains in _executions(rec) for _goal in gains]
    assert len(flown_) == len(hosted)
    by = dict(zip(flown_, hosted, strict=True))
    setdown = tuple(CLOSE + CARRY) if one_motion else tuple(CARRY)
    assert setdown in by and by[setdown] is False  # the watch is polled from the execution's first sample
    home_planned = [at for name, at in rec.plans if name == "home"][-1]
    if one_motion:
        assert by[tuple(RELEASED)] is False and home_planned <= rec.events.index("grip:close")
        return
    # the clear's execution hosts the carry's plan (no watch on it), the lift's nothing; the retreat's, home's
    assert by[tuple(CLEAR)] is True and by[tuple(LIFTED)] is False and by[tuple(RELEASED)] is True
    assert home_planned == rec.events.index("place:retreat") + 1 == rec.events.index("home")
    (ahead,) = (r for r in rows if r["leg"] == "home_ahead")
    assert ahead["flown"] is True  # ... and flown from where the retreat ended: no planner call at rest
    assert rec.legs["home"].traj.points[0].positions == pytest.approx(rec.legs["place:retreat"].goal_joints)


def test_with_the_slip_check_off_the_close_the_lift_and_the_clear_host_the_carry_s_plan_as_before(
    ctx, monkeypatch, tmp_path
):
    """SLIP_CHECK off, the spot chosen after the lift: the close, the lift and the clear are one execution,
    and it hosts the carry's plan to the scene camera's best spot (carry_ahead), as flown before the fingers
    were read at the lift's top — planned while it flies, never at rest after it."""
    monkeypatch.setattr(rlo, "SLIP_CHECK", False)
    hosted = _hosting(ctx, monkeypatch)
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], one_motion=False)
    assert code == 0
    flown_ = [tuple(names) for names, gains in _executions(rec) for _goal in gains]
    by = dict(zip(flown_, hosted, strict=True))
    assert by[tuple(CLOSE)] is True
    assert [at for name, at in rec.plans if name == "lid:carry"] == [rec.events.index("lid:clear") + 1]


@pytest.mark.parametrize("check", [True, False], ids=["the slip check on", "off"])
def test_a_set_down_that_feels_no_table_puts_the_lid_back_on_the_box_the_slip_check_on_or_off(
    ctx, monkeypatch, tmp_path, check
):
    """The lid lifted is the lid's way back onto the box (ctx.lid_lifted): with the slip check off it is
    set before the close and all after it fly, as it was; on, once the lift's top reads the lid held. Either
    way, the one spot a run tries here felt no table, and the lid goes back on the box where it was gripped,
    never held over the table with the run stopped."""
    monkeypatch.setattr(rlo, "SLIP_CHECK", check)
    monkeypatch.setattr(rlo, "SETDOWN_SPOTS", 1)
    monkeypatch.delenv(rlo.RUN_BUDGET_ENV, raising=False)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown="never"
    )
    assert code == 1 and "place:open" not in rec.events
    assert rec.events[-5:] == ["lid:back-over", "lid:put-back", "lid:release", "lid:rise-off", "home"]
    (back,) = (r for r in rows if r["leg"] == "lid_put_back")
    assert back["ok"] is True


def test_a_home_that_does_not_plan_while_the_retreat_flies_is_planned_once_more_at_rest(ctx, monkeypatch, tmp_path):
    """The home hosted by the retreat is refused (the planner can): the lid is let go and the hand back up
    all the same, and home is planned once more where the arm stands, as it was before."""
    plans = _home_plans(monkeypatch, refuse=(2,))  # the 1st is the way back's, from the look pose
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], one_motion=False)
    assert code == 0 and rec.events[-3:] == HOME
    assert [(at is not None, legs is not None) for at, legs in plans] == [(True, True), (True, False), (False, True)]
    assert plans[1][0] == pytest.approx(rec.legs["place:retreat"].goal_joints)
    assert not [r for r in rows if r["leg"] == "home_ahead"]  # none in hand: planned at rest


# ---- the table the set-down goes by, in the whole run (review 2026-11-17) ---------------------------------


def _touch_table_z(chain):
    """Where _full_flow's `touch_table` has the set-down's table: setdown_table_z's rule on the fake arm,
    whose fk stands the pads at one height whatever the joints, and on _full_flow's fix, the lid's top
    121 mm over its table — as far under the lid's top as the cameras saw it, the top where the fingers
    hold it."""
    from box_opening.tasks.press_contact import pads_z

    return pads_z(chain, [0.0] * 7) + rlo.GRIP_BELOW_LID_M - (BUTTON[2] - TABLE_Z)


def _setdown_by(ctx, chain, rows, table):
    """The run's set-down went by the table at `table`, not the cameras': the lid's spot, the row that
    records it, and the lines flown down onto it."""
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["xyz"][2] == pytest.approx(table, abs=1e-4) and ctx.lid_drop.xyz[2] == pytest.approx(table)
    assert spot["table"]["z"] == pytest.approx(TABLE_Z, abs=1e-4)  # the cameras' own, kept beside it
    assert spot["table"]["setdown_z"] == pytest.approx(table, abs=1e-4)
    # the way down ends SETDOWN_SLOW_M over where the lid meets THAT table, the touch SETDOWN_PAST_M under it
    _quat, contact, _hover = rlo.setdown_poses(ctx, ctx.lid_drop)
    cameras = ContainerPose(xyz=(*ctx.lid_drop.xyz[:2], TABLE_Z), yaw=ctx.lid_drop.yaw)
    assert contact[2] - rlo.setdown_poses(ctx, cameras)[1][2] == pytest.approx(table - TABLE_Z)
    ends = [xyz[2] for xyz, _q in chain.lines if xyz[:2] == pytest.approx(contact[:2])]
    assert any(z == pytest.approx(contact[2] + rlo.SETDOWN_SLOW_M) for z in ends)
    assert any(z == pytest.approx(contact[2] - rlo.SETDOWN_PAST_M) for z in ends)
    assert not any(z < contact[2] - rlo.SETDOWN_PAST_M - 1e-6 for z in ends)  # and nothing flies lower
    return spot


@pytest.mark.parametrize("from_press", [False, True], ids=["gripped from the look pose", "gripped from the press"])
def test_the_one_motion_sets_the_lid_down_by_the_table_moved_to_where_the_fingers_hold_the_lid(
    ctx, monkeypatch, tmp_path, capsys, from_press
):
    """2026-11-13 and 11-17: the set-down's plan stood 46-55 mm under the table, built on the wrist
    camera's heights; setdown_table_z moves the table by where the fingers hold the lid's top. The function
    was tested alone and every run in these tests flew with it switched off (review 2026-11-17: with
    spot_candidates made to ignore it, every test stayed green). Here it is in the whole run. The fake
    arm's fingers hold the knob 63 mm over where the cameras' table and the box's height put the lid's top:
    the spot planned while the hand comes down — before any lift is on the run's context, by the joints
    the knob is gripped at handed to the lookahead (grip_ahead, grip_ahead_rise) —, the plan's contact and
    the touch's end all stand 63 mm over the cameras' table, and the run says so."""
    code, rec, chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], touch_table=True, from_press=from_press
    )
    assert code == 0 and "spot-stop" not in rec.events
    table = _touch_table_z(chain)
    assert table == pytest.approx(TABLE_Z + 0.063, abs=5e-4)
    spot = _setdown_by(ctx, chain, rows, table)
    assert spot["chosen"] == "ahead, with the scene camera"
    out = capsys.readouterr().out
    assert "the table the lid is set down by: %.3f, 63 mm over the cameras' %.3f" % (table, TABLE_Z) in out
    assert "lid goes to [%.2f, %.2f, %.3f]" % (*ctx.lid_drop.xyz[:2], table) in out


@pytest.mark.parametrize("ahead", [True, False], ids=["the carry planned as the lift flew", "the carry planned there"])
def test_the_spot_chosen_after_the_lift_is_set_down_by_the_table_moved_to_where_the_fingers_hold_the_lid(
    ctx, monkeypatch, tmp_path, ahead
):
    """The same where the spot is chosen with the lid lifted (choose_and_carry): the table moved by the
    lift's own grip (ctx.lid_lifted) — for the carry planned while the lift flew (carry_ahead, which is
    handed no grip there), and for the one planned at the spot look where none was — the spot, its row
    and the set-down's lines on it."""
    if not ahead:
        monkeypatch.setattr(rlo, "carry_ahead", lambda *a, **k: None)
    code, rec, chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], touch_table=True, one_motion=False
    )
    assert code == 0 and "spot-stop" in rec.events
    spot = _setdown_by(ctx, chain, rows, _touch_table_z(chain))
    assert (spot["ahead"] is not None and spot["ahead"]["flown"] is True) if ahead else spot["ahead"] is None
    # planned while the lift flew, or at the spot look
    planned = [at for name, at in rec.plans if name == "lid:carry"]
    assert planned == [rec.events.index("spot-stop") + (0 if ahead else 1)]


# ---- the 19 set-downs flown onto the table, through the watch (review 2026-11-17) -------------------------


def _older(name, past=None):
    """One of the 19 set-downs flown onto the table before the watch (setdown_flown.SETDOWNS_OLDER) fed to
    the set-down's watch as the client fed it — the plan where setdown_table_z has it, the touch ending
    `past` under it (None: SETDOWN_PAST_M) —: each kept sample down to where the reference stands at that
    end, or to the flight's own end where that is higher. Returns (the watch, where the reference's pads
    stood over the plan as it stopped the descent, or None)."""
    top, past = 0.25, rlo.SETDOWN_PAST_M if past is None else past
    rows = [(0.02 + t, ref, pads) for t, ref, pads in flown.older_samples(name)]
    total = rows[-1][0]
    traj = SimpleNamespace(
        points=[
            SimpleNamespace(
                positions=[top + ref + dp.DOWN_CONTACT_TOOL[2]] + [0.0] * 6,
                time_from_start=SimpleNamespace(sec=int(t), nanosec=int(round((t - int(t)) * 1e9))),
            )
            for t, ref, _pads in rows
        ]
    )
    info = {"sent_at": 0.0, "sent_traj": traj, "feedback_q": []}
    det = rlo.SetdownContact(_Z(), SimpleNamespace(last_execution=info), top, top + rlo.SETDOWN_WATCH_M, top - past)
    for t, ref, pads in rows:
        if det.armed_t is not None and ref < -past:
            break
        info["feedback_q"].append((t, t / total, [top + pads + dp.DOWN_CONTACT_TOOL[2]] + [0.0] * 6, None))
        if det(t / total):
            return det, ref
    return det, None


# Where the watch has each of them meet the table (mm over the plan, the rule's own dating): the 17 it feels
# with the touch ending SETDOWN_PAST_M under the plan, as replayed before the second review of 2026-11-17
_OLDER_FELT_MM = {
    "20261029-120248": 12.0,
    "20261029-120459": 15.9,
    "20261029-133204": 8.8,
    "20261029-133716": 7.0,
    "20261029-143035": 0.6,
    "20261029-145127": 9.8,
    "20261029-150250": 12.6,
    "20261030-100830": 24.0,
    "20261030-133221": 8.3,
    "20261030-133311": 16.2,
    "20261030-133506": 21.4,
    "20261030-133548": 13.7,
    "20261030-142532": 11.8,
    "20261030-142611": 23.5,
    "20261104-123929": 9.8,
    "20261104-124050": 7.3,
    "20261104-124212": 8.2,
}


def test_the_set_downs_flown_onto_the_table_are_felt_as_the_table_before_the_touch_ends_at_todays_pace():
    """The 19 set-downs flown onto the table before the watch (2026-10-29 to 11-04), replayed through it
    with the plan where setdown_table_z has it and the touch ending SETDOWN_PAST_M (8 mm) under that.

    None reads as something holding the lid up, and none as a rise above the band: a real table is the
    table, -0.4..+26 mm over the plan. Of the 18 that kept the lid, the 12 flown at today's touch pace
    (53-61 mm/s) are all felt, the reference still 4 mm or more from the touch's end (the least: 10-29
    12:04, a lid that settled slowly, felt 3.4 mm under the plan). Of the 6 flown with the touch at twice
    that (104-125 mm/s, #89: the owner found it "too hard"), five are felt, 2.0-6.4 mm under the plan;
    10-29 14:45 is not — its lid met the table 2 mm over the plan with the pads 6 mm behind the reference
    and settled as the hand came on, the rise seen only 14 mm under the plan. Review 2026-11-17: that one
    would have been carried back to the box. The touch is not made deeper for it (SETDOWN_PAST_M's
    note); this pins what 8 mm does and does not feel. The one whose lid had slipped out on the way
    (10-30 13:28) is not felt at all."""
    older = flown.SETDOWNS_OLDER
    felt, began = {}, {}
    for name in older:
        det, at = _older(name)
        rec = det.record()
        assert rec["verdict"] in (None, "never") and rec["early"] == [], name  # never "held", never "early"
        assert det.credible() == (at is not None)
        felt[name] = (at, rec.get("above_top_mm"))
        began[name] = rec.get("began_above_mm")
    kept = [name for name in sorted(older) if older[name]["kept"]]
    today = [name for name in kept if older[name]["touch"] < 70]
    faster = [name for name in kept if older[name]["touch"] > 100]
    assert (len(older), len(kept), len(today), len(faster)) == (19, 18, 12, 6)
    assert all(felt[name][0] is not None for name in today)
    assert min(felt[name][0] for name in today) > -(rlo.SETDOWN_PAST_M - 0.004)
    assert [name for name in faster if felt[name][0] is None] == ["20261029-144545"]
    assert all(-0.0065 < felt[name][0] < -0.0015 for name in faster if felt[name][0] is not None)
    assert all(-1.0 < above < 27.0 for at, above in felt.values() if at is not None)  # where each met the table
    # ... each at the height the rule that felt it dates it to, as before the second review of 2026-11-17
    # (mm over the plan), the reference where it was then (the same samples stop the descent) ...
    assert {name: above for name, (at, above) in felt.items() if at is not None} == pytest.approx(
        _OLDER_FELT_MM, abs=0.11
    )
    # ... and what holds the pads up there is the table alone: they had come freely down to +1..+27 mm over
    # the plan before it, inside the band every time (the nearest 8 mm under its edge: 10-30 10:08)
    assert all(1.0 < began[name] < 27.5 for name in _OLDER_FELT_MM) and began["20261030-100830"] == max(
        began[name] for name in _OLDER_FELT_MM
    )
    assert felt["20261030-132845"][0] is None and not older["20261030-132845"]["kept"]
    # 14:45's is felt only by a touch that goes 14 mm under the plan
    assert _older("20261029-144545", past=0.012)[1] is None
    det, at = _older("20261029-144545", past=0.016)
    assert det.credible() and at == pytest.approx(-0.014, abs=0.001)


# ---- spot after spot (owner 2026-11-19: "it should keep trying spots, assume tere will always be a spot for the
# lid") ---------------------------------------------------------------------------------------------------------


def _lid_wide(ctx):
    return max(ctx.model.lid_dims[:2])


def _after_first_touch(rec):
    return rec.events[rec.events.index("place:touch") + 1 :]


def test_spot_after_spot_no_table_felt_at_any_ends_on_the_box_after_as_many_spots_as_a_run_tries(
    ctx, monkeypatch, tmp_path, capsys
):
    """No spot's set-down feels the table (a run by hand: nothing times it). The lid goes on from spot
    to spot — each chosen by the same rules, each a lid's width or more from every spot left before it,
    each on table the cameras measured — and never an unbounded number of them: after SETDOWN_SPOTS the
    lid goes back on the box, the last resort, and the run says how it ended. It is never let go."""
    monkeypatch.delenv(rlo.RUN_BUDGET_ENV, raising=False)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown="never"
    )
    assert code == 1 and "place:open" not in rec.events
    assert rec.events.count("place:touch") == rlo.SETDOWN_SPOTS == len(rec.setdowns) == 6
    assert rec.events.count("lid:back-up") == rlo.SETDOWN_SPOTS  # up from each; from the last, on to the box
    assert rec.events[-5:] == ["lid:back-over", "lid:put-back", "lid:release", "lid:rise-off", "home"]
    spots = [d for d, _how in rec.setdowns]
    for i, a in enumerate(spots):
        assert rlo.box_clearance(ctx, a) >= 0.0
        for b in spots[:i]:
            assert math.hypot(a.xyz[0] - b.xyz[0], a.xyz[1] - b.xyz[1]) >= _lid_wide(ctx)
    left = [r for r in rows if r["leg"] == "lid_spot_left"]
    assert [r["spot"] for r in left] == [1, 2, 3, 4, 5, 6]
    assert [r["next"] for r in left] == ["another spot"] * 5 + ["the box"]
    assert left[-1]["why_the_box"] == "6 spots is as many as a run tries (SETDOWN_SPOTS)"
    (back,) = (r for r in rows if r["leg"] == "lid_put_back")
    assert back["ok"] is True and "no other spot is tried: 6 spots is as many as a run tries" in back["why"]
    out = capsys.readouterr().out
    assert out.count("the lid is not let go: up with it and on to another spot") == 5
    assert "back onto the box (no other spot is tried: 6 spots is as many as a run tries (SETDOWN_SPOTS))" in out
    # what the line before each set-down promises is what follows one that feels no table: the last spot's, the box
    flies = {int(t.split()[2].rstrip(",")): t for t in out.splitlines() if t.startswith("[press_demo] SPOT ")}
    assert sorted(flies) == [2, 3, 4, 5, 6]
    assert all(flies[n].endswith("held up higher, up again with it and on to another spot") for n in (2, 3, 4, 5))
    assert flies[6].endswith("held up higher, back onto the box (the last of the 6 spots a run tries)")
    assert "SET-DOWN CONTACT" not in out and "DONE" not in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")


def _budget(monkeypatch, left_s, go=False, s=90.0):
    """The engine's hand-over (node.budget_env), as if the run had `left_s` of its `s` seconds left."""
    import time

    told = {"s": s, "from": time.monotonic() - (s - left_s), "go": go}
    monkeypatch.setenv(rlo.RUN_BUDGET_ENV, json.dumps(told))


@pytest.mark.parametrize("left_s, goes_on", [(60.0, True), (45.0, True), (25.0, False), (5.0, False)])
def test_no_further_spot_is_started_that_the_runs_time_does_not_hold_with_the_way_back_to_the_box(
    ctx, monkeypatch, tmp_path, capsys, left_s, goes_on
):
    """The engine stops a run at its budget with a Ctrl+C wherever it is (node.RUN_BUDGET_S), and a run
    cut with the lid in its fingers is the arm holding it. A further spot is started only where the
    run's time still holds it and, should it feel no table either, the way back to the box, the release
    and home after it: 35 s by the records (CHOICE_S + SPOT_S + BOX_S + END_S). With less left, the lid
    goes back on the box at once — even where that is less than the way back takes: the box is still
    the best there is — and the run says how much time was left."""
    assert rlo.CHOICE_S + rlo.SPOT_S + rlo.BOX_S + rlo.END_S == pytest.approx(35.0)
    _budget(monkeypatch, left_s)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["never", "met"]
    )
    (left,) = (r for r in rows if r["leg"] == "lid_spot_left")
    assert left["time_left_s"] == pytest.approx(left_s, abs=5.0)  # (less what the run took up to there)
    out = capsys.readouterr().out
    if goes_on:
        assert (
            code == 0 and _after_first_touch(rec) == ["lid:back-up", *CARRY, *HOME] and left["next"] == "another spot"
        )
        assert "s of the run's time left)" in out
        return
    assert code == 1 and "place:open" not in rec.events and left["next"] == "the box"
    assert _after_first_touch(rec) == [
        "lid:back-up",
        "lid:back-over",
        "lid:put-back",
        "lid:release",
        "lid:rise-off",
        "home",
    ]
    assert "s of the run's time are left: another spot and, should it feel no table either, the way back" in out
    assert "take 35 (12 and 23, on record)" in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")


def _later_reach(monkeypatch, says, on_check=lambda: None):
    """Every reach check of a spot after the first (it is asked with the lid's own joints) answers
    `says`, `on_check()` called at each; the first spot's are the real ones. Returns the checks made."""
    real, made = rlo.drop_reachable, []

    def reach(ctx_, drop, q, seeds=(), held=None, stands=None, q_grip=None):
        if held is None:
            return real(ctx_, drop, q, seeds, q_grip=q_grip)
        on_check()
        made.append(drop)
        return says

    monkeypatch.setattr(rlo, "drop_reachable", reach)
    return made


def _later_plans(monkeypatch):
    """rlo.plan_carry, the plans asked for a spot after the first kept ((spot, kwargs)); all planned as ever."""
    real, asked = rlo.plan_carry, []

    def plan(ctx_, cfg_, q, drop, **kw):
        if not kw.get("first"):
            asked.append((drop, kw))
        return real(ctx_, cfg_, q, drop, **kw)

    monkeypatch.setattr(rlo, "plan_carry", plan)
    return asked


def test_the_clock_is_asked_all_through_the_choice_and_the_box_is_taken_with_its_time_still_in_hand(
    ctx, monkeypatch, tmp_path, capsys
):
    """The choice of the next spot is bounded by the run's clock, not only its beginning: where the hand
    reaches spot after spot of the table no better than the last (each reach check 0.4 s of the run's time
    here), the clock is asked before every one of them, and the moment what is left no longer holds a spot
    and the way back to the box after it (31 s) the choosing stops and the box is taken — with the box's
    own 23 s still in hand. As first written the tiers were gone through with no clock at all (~100 reach
    checks, 4 plans: ~17 s at the robot's rates) and the put-back began with whatever was left: the test
    that stood here pinned one begun with 20 s (the review of 2026-11-19)."""
    clock = {"left": 40.0}
    monkeypatch.setattr(rlo.RunClock, "left_s", lambda self: clock["left"])
    checks = _later_reach(monkeypatch, "no hand reaches it", lambda: clock.update(left=clock["left"] - 0.4))
    plans = _later_plans(monkeypatch)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["never", "met"]
    )
    assert code == 1 and "place:open" not in rec.events and len(rec.setdowns) == 1
    assert _after_first_touch(rec) == [
        "lid:back-up",
        "lid:back-over",
        "lid:put-back",
        "lid:release",
        "lid:rise-off",
        "home",
    ]
    gate = rlo.SPOT_S + rlo.BOX_S + rlo.END_S
    assert gate == pytest.approx(31.0) and len(checks) == 23 and plans == []  # 40 s down to under 31, 0.4 s a check
    assert gate - 0.4 - 1e-9 <= clock["left"] < gate  # stopped at the first check the clock said no to
    assert clock["left"] >= rlo.BOX_S + rlo.END_S  # the put-back begins with what it needs, and its margin
    spots = [r for r in rows if r["leg"] == "lid_spot"]
    assert spots[1]["xyz"] is None and spots[1]["timed_out"] is True and spots[1]["time_left_s"] < gate
    out = capsys.readouterr().out
    assert "and no other spot is tried: the run's time ran out while one was looked for (31 s are left;" in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")
    view = _flight_view(out, code)  # the flight view says why the box was taken
    i = _view_line(view, r" *\d+ SET DOWN  FAIL  spot 1: no table felt, lid kept")
    assert view[i + 1] == "             next  putting the lid back on the box (no time left for another spot)"
    assert view[i + 2].endswith("PUT BACK  ok    lid back on the box, arm home")


def test_a_choice_the_clock_has_no_time_for_asks_no_reach_and_no_plan(ctx, monkeypatch, tmp_path, capsys):
    """The time left as the spot is left holds another (40 s), and by the time the arm stands over it the
    clock says 5: not one reach check is begun and not one plan asked (98 reach checks were, in the review's
    probe of the code before it) — the box at once, since nothing else is possible."""
    left = iter([40.0, 40.0, 40.0])  # before the set-down flies, as the spot is left, and for its row
    monkeypatch.setattr(rlo.RunClock, "left_s", lambda self: next(left, 5.0))
    checks = _later_reach(monkeypatch, None)
    plans = _later_plans(monkeypatch)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["never", "met"]
    )
    assert code == 1 and checks == [] and plans == [] and "spot-stop" not in rec.events
    assert _after_first_touch(rec) == [
        "lid:back-up",
        "lid:back-over",
        "lid:put-back",
        "lid:release",
        "lid:rise-off",
        "home",
    ]
    spots = [r for r in rows if r["leg"] == "lid_spot"]
    assert spots[1]["timed_out"] is True and spots[1]["searched"] == []
    assert "the run's time ran out while one was looked for (5 s are left;" in capsys.readouterr().out


@pytest.mark.parametrize("gone_in, plans", [("a reach check", 0), ("a plan", 1)])
def test_the_time_is_asked_before_each_plan_too(ctx, monkeypatch, tmp_path, gone_in, plans):
    """A reach check is an IK walk and a plan can take a second and more. The time runs out during the
    reach check that passes a later spot: its carry is not planned. It runs out during a plan the planner
    refuses: no second spot is looked at, no second plan asked."""
    clock = {"left": 40.0}
    monkeypatch.setattr(rlo.RunClock, "left_s", lambda self: clock["left"])
    if gone_in == "a reach check":
        _later_reach(monkeypatch, None, lambda: clock.update(left=30.0))
    real, asked = rlo.plan_carry, []

    def plan(ctx_, cfg_, q, drop, **kw):
        if kw.get("first"):
            return real(ctx_, cfg_, q, drop, **kw)
        asked.append(drop)
        clock["left"] = 30.0
        return None, "the carry (walked: no; planned: no)"

    monkeypatch.setattr(rlo, "plan_carry", plan)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["never", "met"]
    )
    assert code == 1 and len(asked) == plans and len(rec.setdowns) == 1
    spots = [r for r in rows if r["leg"] == "lid_spot"]
    assert spots[1]["timed_out"] is True and spots[1]["searched"] == ["the tiers"]


@pytest.mark.parametrize("flight, goes_on", [(3.0, True), (20.2, False)])
def test_the_time_before_a_carry_is_sent_is_asked_for_that_carrys_own_flight(
    ctx, monkeypatch, tmp_path, capsys, flight, goes_on
):
    """The time is asked once more before the chosen spot's carry is sent — for the flight this carry is
    as the runner will fly it (flight_s) and the way back up after it (SPOT_UP_S), not for the 8 s a spot
    takes on record: with 45 s left a carry of 3 s goes (5.5 and the box's 23), one of 20 s does not (it
    and the way back to the box need 45.7), and the lid goes back on the box from over the spot it was
    left at. The line before the set-down that does fly says what is known as it is said: the run is
    timed, 45 s are left now, and another spot follows only where the time then still holds one."""
    monkeypatch.setattr(rlo.RunClock, "left_s", lambda self: 45.0)
    monkeypatch.setattr(rlo, "flight_s", lambda runner, legs: flight if len(legs) == 3 else 1.0)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["never", "met"]
    )
    spots = [r for r in rows if r["leg"] == "lid_spot"]
    assert spots[1]["flight_s"] == pytest.approx(flight) and spots[1]["tier"] is not None
    out = capsys.readouterr().out
    if goes_on:
        assert code == 0 and spots[1]["xyz"] is not None and len(rec.setdowns) == 2
        (line,) = (text for text in out.splitlines() if text.startswith("[press_demo] SPOT 2, ONE MOTION:"))
        assert line.endswith(
            "held up higher, up again with it, and on to another spot only where the run's time then still holds "
            "one and the way back to the box after it (45 s are left now, 35 are asked then), else back onto the box"
        )
        return
    assert code == 1 and spots[1]["xyz"] is None and len(rec.setdowns) == 1
    assert _after_first_touch(rec) == [
        "lid:back-up",
        "lid:back-over",
        "lid:put-back",
        "lid:release",
        "lid:rise-off",
        "home",
    ]
    assert (
        "and no other spot is tried: 45 s of the run's time are left" in out
        and "take 46 (23 by this spot's own carry and 23, on record)" in out
    )
    assert "SPOT 2, ONE MOTION:" not in out


def test_the_runner_says_how_long_a_carry_flies_before_it_is_sent(ctx, monkeypatch, tmp_path):
    """flight_s: the carry's legs as the runner will re-time them (its preview's own sum), None where
    that cannot be told."""
    from conftest import leg as make_leg

    from box_opening.runtime.runner import Runner

    runner = Runner(ctx.client, log_dir=tmp_path)
    a = make_leg("lid:carry", start=[0.0] * 7, end=[0.3] * 7, speed=1.0)
    b = make_leg("place:down", start=[0.3] * 7, end=[0.35] * 7, speed=0.55)
    one, both = rlo.flight_s(runner, [a]), rlo.flight_s(runner, [a, b])
    assert one is not None and 0.0 < one < both < 30.0
    assert rlo.flight_s(runner, [SimpleNamespace(kind=a.kind, traj=None, guard=None)]) is None


def test_the_run_reads_its_time_from_what_the_engine_handed_it_and_from_its_own_go(tmp_path, capsys):
    """RunClock: the engine's hand-over (node.budget_env) is the seconds the run has, the time they count
    from on the host's monotonic clock (the engine and the run are two processes on one host: no step of
    the wall clock moves it), and whether they start again at each go (a goal sent by hand:
    node.Capability._follow counts such a run's budget from its last go). The go's time is the run's own
    record's — the 'line_up' row of stage 'go' press_demo.line_up_watch writes as it hears one, stamped by
    the wall clock and put on the engine's clock by what the two differ by; never later than now, never
    before the budget's own start. Nothing handed: nothing times the run."""
    now, wall = [1000.0], [5000.0]

    def clock(env, runner=None):
        return rlo.RunClock(runner, env=env, now=lambda: now[0], wall=lambda: wall[0])

    nothing = clock({})
    assert nothing.left_s() is None and nothing.unreadable is None
    told = {"s": 90.0, "from": 940.0, "go": False}
    assert clock({rlo.RUN_BUDGET_ENV: json.dumps(told)}).left_s() == pytest.approx(30.0)
    now[0], wall[0] = 1040.0, 5040.0
    assert clock({rlo.RUN_BUDGET_ENV: json.dumps(told)}).left_s() == pytest.approx(-10.0)  # past it: said as it is
    wall[0] = 9999.0  # the wall clock stepped: nothing of the budget moves with it
    assert clock({rlo.RUN_BUDGET_ENV: json.dumps(told)}).left_s() == pytest.approx(-10.0)
    # a goal sent by hand: from its last go, where the run has had one
    now[0], wall[0] = 1000.0, 5000.0
    record = tmp_path / "run-x.jsonl"
    runner = SimpleNamespace(_log_path=record)
    by_hand = {rlo.RUN_BUDGET_ENV: json.dumps(dict(told, go=True))}
    assert clock(by_hand, SimpleNamespace(_log_path=None)).left_s() == pytest.approx(30.0)  # no record yet
    assert clock(by_hand, runner).left_s() == pytest.approx(30.0)  # ... or none that can be read: from its start

    def rows(*stamps):
        record.write_text("".join(json.dumps(r) + "\n" for r in stamps) + "not json\n")

    rows(
        {"t": 4950.0, "leg": "line_up", "kind": "note", "stage": "go"},
        {"t": 4960.0, "leg": "scene_fix", "kind": "note"},
        {"t": 4985.0, "leg": "line_up", "kind": "note", "stage": "go"},  # guided in the middle of the run: its last
        {"t": 4990.0, "leg": "line_up", "kind": "note", "stage": "stop"},
    )
    by_hand_clock = clock(by_hand, runner)
    assert by_hand_clock.left_s() == pytest.approx(75.0)  # the go 15 s ago on either clock
    # ... which moves nothing under the orchestrator's 120 s
    assert clock({rlo.RUN_BUDGET_ENV: json.dumps(told)}, runner).left_s() == pytest.approx(30.0)
    # a row written since is read (the record is read again only when it has grown: every reach check asks)
    now[0], wall[0] = 1010.0, 5010.0
    assert by_hand_clock.left_s() == pytest.approx(65.0)
    rows({"t": 5008.0, "leg": "line_up", "kind": "note", "stage": "go"}, {"t": 5009.0, "leg": "still", "kind": "note"})
    assert by_hand_clock.left_s() == pytest.approx(88.0)
    # a go dated after now (the wall clock stepped back since) is now; one before the budget began is its start
    rows({"t": 5030.0, "leg": "line_up", "kind": "note", "stage": "go"})
    assert clock(by_hand, runner).left_s() == pytest.approx(90.0)
    rows({"t": 4000.0, "leg": "line_up", "kind": "note", "stage": "go"})
    assert clock(by_hand, runner).left_s() == pytest.approx(20.0)


@pytest.mark.parametrize(
    "handed",
    [
        "",
        "ninety",
        "null",
        "0",
        "true",
        '"x"',
        "[90]",
        "{}",
        '{"s": 90.0}',
        '{"s": "90", "from": "1"}',
        '{"s": true, "from": 1}',
        '{"s": NaN, "from": 1}',
        '{"s": 1e999, "from": 1}',
        '{"s": 90, "from": null}',
        '{"s": 90, "from": 1, "go": "no"}',
    ],
)
def test_a_budget_that_is_there_and_cannot_be_read_fails_closed(handed, capsys):
    """Only an absent budget means nothing times the run (the command line's). One that is there and does
    not read as one means an engine IS timing this run and the run does not know by how much: its clock
    says nothing is left, so no further spot is ever started on it, and it says what it was handed. As
    first written every one of these read as "nothing handed", and such a run would have gone from spot to
    spot with the engine's Ctrl+C due (the review of 2026-11-19)."""
    clock = rlo.RunClock(env={rlo.RUN_BUDGET_ENV: handed}, now=lambda: 10.0)
    assert clock.left_s() == 0.0 and clock.unreadable is not None and repr(handed) in clock.unreadable
    assert "cannot be read" in capsys.readouterr().out
    search = rlo.SpotSearch(SimpleNamespace(), None, None, None, None, 0.0, 0.0)
    search.clock = clock
    assert "cannot be read" in search.no_more(0.0) and search.out_of_time()
    assert search.after_this() == ("box", "the run's time cannot be read")
    assert clock.known_s() is None  # the 0.0 is the rule's, not a time: never said or recorded as one
    # ... while a budget that reads, however little it leaves, is a budget
    assert rlo.RunClock(env={rlo.RUN_BUDGET_ENV: '{"s": -5, "from": 0}'}, now=lambda: 10.0).left_s() == -15.0
    assert rlo.RunClock(env={rlo.RUN_BUDGET_ENV: '{"s": 90, "from": 1}'}, now=lambda: 10.0).from_go is False


def test_a_budget_stamped_on_another_clock_is_one_that_cannot_be_read(capsys):
    """A budget that reads as one and counts from a time this run cannot have been started at on this
    host's monotonic clock: later than now (one stamped by time.time() read as 1.8e9 s left; one 60 s
    ahead as 150 s left of a 90 s budget), or older than the run's own seconds and an hour. Both were
    taken as they stood and failed OPEN — every spot tried, the engine's Ctrl+C due (the second review of
    2026-11-19). They are budgets that cannot be read: nothing is left, no further spot."""
    now = 5000.0

    def clock(since, s=90.0):
        told = json.dumps({"s": s, "from": since, "go": False})
        return rlo.RunClock(env={rlo.RUN_BUDGET_ENV: told}, now=lambda: now)

    for since, why in (
        (1.8e9, "after now on this host's monotonic clock"),  # time.time()'s
        (now + 60.0, "it counts from 60 s after now"),
        (now + 1.5, "after now"),
        (now - 90.0 - 3601.0, "no run is that old"),
    ):
        stamped = clock(since)
        assert stamped.left_s() == 0.0 and stamped.known_s() is None, since
        assert why in stamped.unreadable and "cannot be read" in capsys.readouterr().out
        search = rlo.SpotSearch(SimpleNamespace(), None, None, None, None, 0.0, 0.0)
        search.clock = stamped
        assert "cannot be read" in search.no_more(0.0) and search.out_of_time()
    assert (rlo.RUN_FROM_AHEAD_S, rlo.RUN_FROM_OLD_S) == (1.0, 3600.0)
    # the engine's rounding of its own clock, a run past its time, a long one: budgets, read as they stand
    assert clock(now + 0.0004).left_s() == pytest.approx(90.0, abs=1e-3)
    assert clock(now - 200.0).left_s() == pytest.approx(-110.0)
    assert clock(now - 90.0 - 3599.0).left_s() == pytest.approx(-3599.0)
    assert clock(now - 3000.0, s=-5.0).left_s() == pytest.approx(-3005.0)  # (a budget a line-up used up: its hour too)
    assert clock(now - 30.0).unreadable is None and clock(now - 30.0).known_s() == pytest.approx(60.0)


@pytest.mark.parametrize("handed", ["ninety", "the wall clock's"])
def test_a_run_whose_budget_cannot_be_read_takes_the_lid_to_no_second_spot(ctx, monkeypatch, tmp_path, capsys, handed):
    """The same, in the run — a budget that does not read, and one stamped by time.time(): its first
    set-down feels no table, and the lid goes back on the box. Nothing the run says or records gives a
    time it does not know: not "0 s left"."""
    import time

    if handed == "the wall clock's":
        handed = json.dumps({"s": 90.0, "from": round(time.time(), 3), "go": False})
    monkeypatch.setenv(rlo.RUN_BUDGET_ENV, handed)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["never", "met"]
    )
    assert code == 1 and len(rec.setdowns) == 1 and "place:open" not in rec.events
    assert _after_first_touch(rec) == [
        "lid:back-up",
        "lid:back-over",
        "lid:put-back",
        "lid:release",
        "lid:rise-off",
        "home",
    ]
    (left,) = (r for r in rows if r["leg"] == "lid_spot_left")
    assert left["next"] == "the box" and "cannot be read" in left["why_the_box"] and left["time_left_s"] is None
    out = capsys.readouterr().out
    # said before the set-down flew, too: no "on to another spot" promised of a run that will try none
    assert "held up higher, back onto the box (the run's time cannot be read)" in out
    assert "on to another spot" not in out and "0 s are left" not in out and "0 s of the run's time" not in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")
    view = _flight_view(out, code)
    i = _view_line(view, r" *\d+ SET DOWN  FAIL  spot 1: no table felt, lid kept")
    assert view[i + 1] == "             next  carrying the lid back to the box (the run's time cannot be read)"


def test_a_first_choice_ended_by_a_time_that_cannot_be_read_says_that_and_no_seconds(
    ctx, monkeypatch, tmp_path, capsys
):
    """No spot of the tiers has a carry that plans, and the run's time cannot be read: the wider search
    is not begun (nothing says the box's own time is in hand), the lid goes back on the box, and the
    put-back says why as it is known — the time cannot be read. It said "0 s are left", the rule's
    fail-closed answer taken for a time (the second review of 2026-11-19)."""
    monkeypatch.setenv(rlo.RUN_BUDGET_ENV, "ninety")
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, refuse_carry=True
    )
    assert code == 1 and "lid:carry" not in rec.events
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["searched"] == ["the tiers"]
    out = capsys.readouterr().out
    assert "and no more of the table is looked at: the run's time cannot be read" in out
    assert "s are left" not in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")


def test_the_line_before_a_set_down_says_only_what_is_known_as_it_is_said(ctx, monkeypatch, tmp_path, capsys):
    """What follows a set-down that feels no table depends on the run's clock THEN, which is not known as
    the set-down is sent: the line predicted it from the planned flight, and a set-down that something
    stops early ends sooner than planned — with 36 s left it said "back onto the box" and the run, 36 s
    still in hand as the spot was left, went on to another (the second review of 2026-11-19). The line
    says the box only where that is certain (the last spot, a time that cannot be read); of a timed run,
    another spot only where the time then still holds one; of a run nothing times, another spot."""
    search = rlo.SpotSearch(SimpleNamespace(), None, None, None, None, 0.0, 0.0)
    search.clock = SimpleNamespace(unreadable=None, left_s=lambda: None)
    assert search.after_this() is None
    search.clock = SimpleNamespace(unreadable=None, left_s=lambda: 12.0)
    assert search.after_this() == ("time", 12.0)  # however little: what the clock says then is then's
    search.spots = rlo.SETDOWN_SPOTS
    assert search.after_this() == ("box", "the last of the 6 spots a run tries")
    carry = SimpleNamespace(over_m=0.008)
    assert rlo._touch_says(carry).endswith("held up higher, up again with it and on to another spot")
    assert rlo._touch_says(carry, ("box", "why")).endswith("held up higher, back onto the box (why)")
    timed = rlo._touch_says(carry, ("time", 36.4))
    assert timed.endswith(
        "held up higher, up again with it, and on to another spot only where the run's time then still holds one "
        "and the way back to the box after it (36 s are left now, 35 are asked then), else back onto the box"
    )
    # in the run: 36 s left all along, something holds the lid up at the first spot, and the lid goes on
    monkeypatch.setattr(rlo.RunClock, "left_s", lambda self: 36.0)
    code, rec, _chain, _rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["held", "met"]
    )
    assert code == 0 and [how for _d, how in rec.setdowns] == ["held", "met"]
    out = capsys.readouterr().out
    said = [text for text in out.splitlines() if "ONE MOTION" in text and "held up higher" in text]
    assert len(said) == 2 and all(text.endswith(timed.split("held up higher, ")[1]) for text in said)
    assert "back onto the box (the run's time" not in out


def test_the_runs_own_line_up_writes_the_go_row_its_clock_reads():
    """The clock's go is press_demo.line_up_watch's own note: this pins the row it reads to the line
    that writes it (a renamed stage would silently count every by-hand run from its start)."""
    import inspect

    from box_opening.tasks import press_demo as pd

    assert 'runner.note("line_up", stage="go"' in inspect.getsource(pd.line_up_watch)


def test_a_spot_the_lid_was_left_at_is_set_aside_with_the_lids_own_footprint_round_it(ctx, monkeypatch):
    """SpotSearch.aside: a spot whose lid would lie on any of the place the lid was held over at a spot
    it was left at (their centres nearer than the lid is wide) is set aside for the run; spot_candidates
    passes such spots over, counted, never a try. Nothing left: nothing set aside."""
    from box_opening.runtime import approach

    monkeypatch.setattr(approach, "_chain", lambda: _Chain())
    bare = _bare(monkeypatch, ctx)
    search = rlo.SpotSearch(ctx, None, None, None, bare, -0.07, -0.07)
    offered = [d for d, _t, _s in rlo.spot_candidates(ctx, bare, -0.07, [0.0] * 7, reach=lambda *a: None)]
    first = offered[0]
    assert not search.aside(first)
    was = search.leave(first, "beside the box", "never", "the touch ended ...")
    assert (was.n, was.drop, was.verdict) == (1, first, "never") and "spot 1 at [" in was.says()
    wide = _lid_wide(ctx)
    near = ContainerPose(xyz=(first.xyz[0] + wide - 0.001, first.xyz[1], -0.07), yaw=0.0)
    far = ContainerPose(xyz=(first.xyz[0] + wide + 0.001, first.xyz[1], -0.07), yaw=0.0)
    assert search.aside(first) and search.aside(near) and not search.aside(far)
    passed = rlo.SpotsPassed()
    again = [
        d
        for d, _t, _s in rlo.spot_candidates(
            ctx, bare, -0.07, [0.0] * 7, reach=lambda *a: None, aside=search.aside, passed=passed
        )
    ]
    assert again and passed.aside >= 2  # straight down and leaning, at the least
    for d in again:
        assert math.hypot(d.xyz[0] - first.xyz[0], d.xyz[1] - first.xyz[1]) >= wide
    assert "within the footprint left at a spot where no table was felt" in passed.says()
    # the same rules in the same order, less what is set aside: every spot offered before and not set aside
    # is offered again, in the order it had (a tier that lost spots goes further down its own list)
    keys = [rlo._spot_key(d) for d in offered]
    now = [rlo._spot_key(d) for d in again]
    assert [k for k in now if k in keys] == [k for k, d in zip(keys, offered, strict=True) if not search.aside(d)]


def test_past_every_tier_the_whole_measured_table_is_gone_through_nearest_the_hand_first(ctx, monkeypatch):
    """wider_candidates, for where no tier's spot has a carry that plans: every place on the table the
    cameras measured — not only round the box, not only the first few of a tier — SPOT_APART_M apart,
    the nearest where the hand holds the lid first, each through what every spot must pass (the
    no-land radius, the measured table under the whole lid and the hand, what is set aside), straight
    down first, then leaning. The reach of every place that passes is asked; where those are more than
    WHOLE_TABLE_TRIES, of that many of them evenly from the nearest to the farthest: the whole of the
    table, not the corner of it nearest the hand."""
    from box_opening.runtime import approach

    chain = _Chain()  # its hand stands at [0.5, -0.4]
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    hand = (0.5, -0.4)
    bare = _bare(monkeypatch, ctx)  # 1.2 m across, all of it seen bare
    bx, by = float(ctx.cpose.xyz[0]), float(ctx.cpose.xyz[1])
    tiers = [d for d, _t, _s in rlo.spot_candidates(ctx, bare, -0.07, [0.0] * 7, reach=lambda *a: None)]
    far_tier = max(math.hypot(d.xyz[0] - bx, d.xyz[1] - by) for d in tiers)
    assert far_tier < 0.46  # the tiers look no further from the box than this (NEAREST_MAX_M)
    passed = rlo.SpotsPassed()
    wide = list(rlo.wider_candidates(ctx, bare, -0.07, [0.0] * 7, reach=lambda *a: None, passed=passed))
    assert {tier for _d, tier, _s in wide} == {"the whole table"} == {rlo.WHOLE_TABLE}
    assert "anywhere on the table the cameras measured" in wide[0][2]
    straight = [d for d, _t, _s in wide if rlo._spot_lean(d) == 0.0]
    assert len(straight) == rlo.WHOLE_TABLE_TRIES == 48 and [d for d, _t, _s in wide[:48]] == straight
    out = [math.hypot(d.xyz[0] - hand[0], d.xyz[1] - hand[1]) for d in straight]
    assert out == sorted(out)  # the nearest the hand first
    # the whole table: from one side of what the map saw to the other, far past where the tiers look
    x0, x1, y0, y1 = rlo.clear_table.table_bounds(bare)
    xs, ys = [d.xyz[0] for d in straight], [d.xyz[1] for d in straight]
    assert min(xs) < x0 + 0.3 and max(xs) > x1 - 0.3 and min(ys) < y0 + 0.3 and max(ys) > y1 - 0.3
    assert max(math.hypot(d.xyz[0] - bx, d.xyz[1] - by) for d in straight) > far_tier
    every = rlo._table_points(ctx, bare, -0.07, near=hand)
    assert len(every) > 10 * 48 and passed.no_land > 0  # of some 700 places, the box's own among them, passed over
    for i, d in enumerate(straight):
        assert type(d) is ContainerPose and rlo.box_clearance(ctx, d) >= 0.0
        assert rlo.spot_off_table(ctx, bare, d, [0.0] * 7) is None
        for e in straight[:i]:
            assert math.hypot(d.xyz[0] - e.xyz[0], d.xyz[1] - e.xyz[1]) >= rlo.clear_table.SPOT_APART_M - 1e-9
    # then the same table with the hand leaning SETDOWN_LEAN_DEG; the fake chain's hand does not hold the
    # lid level, so nothing past that lean lands as it must (landing_tilt_deg): none of those is offered
    leaning = [d for d, _t, _s in wide[48:]]
    assert len(leaning) == 48 and all(
        isinstance(d, rlo.LeanSpot) and d.lean_deg == rlo.SETDOWN_LEAN_DEG for d in leaning
    )
    assert "past every spot straight down: the hand leaning 20 deg" in wide[48][2] and passed.tilted > 0
    # a table with no more places than a pass asks the reach of: every one of them that passes, in order — its
    # room asked as before 2026-12-04, unseen cells refusing (clear_table.UNSEEN_REFUSES): the 'tight' count
    monkeypatch.setattr(rlo.clear_table, "UNSEEN_REFUSES", True)
    small = _standing_ring((bx, by), 5.0, 6.0)
    X, Y = small.centres()
    seen = (np.abs(X - (bx + 0.35)) < 0.18) & (np.abs(Y - by) < 0.18)  # a patch of table 0.36 m across
    small = type(small)(small.x0, small.y0, small.cell, small.tall, seen, small.off, small.box_xy)
    pts = rlo._table_points(ctx, small, -0.07, near=hand)
    roomless = rlo.SpotsPassed()
    few = rlo.wider_candidates(ctx, small, -0.07, [0.0] * 7, reach=lambda *a: None, passed=roomless)
    few = [d for d, _t, _s in few if rlo._spot_lean(d) == 0.0]
    assert 4 < len(few) < len(pts) < rlo.WHOLE_TABLE_TRIES  # (near the patch's edge the hand would hang past it)

    def fits(d):
        """On the measured table, the whole lid and the hand; and with a clear spot's room there."""
        lid_r, lid_h = 0.5 * max(ctx.model.lid_dims[:2]), ctx.model.lid_dims[2]
        room = rlo.clear_table.clearance(small, d.xyz[:2], rlo.setdown_poses(ctx, d)[0], lid_r, lid_h)[0]
        return rlo.spot_off_table(ctx, small, d, [0.0] * 7) is None and room >= 0.0

    assert [d.xyz for d in few] == [d.xyz for d in pts if fits(rlo.toward_bowl(ctx, d))]
    # ... the room a 'clear' spot has, which the whole table's places were not asked at all (the review of
    # 2026-11-19): on the measured table by the gate, and nearer what was not seen than the lid or the hand
    # may come — passed over, counted, said
    gated = [d for d in pts if rlo.spot_off_table(ctx, small, rlo.toward_bowl(ctx, d), [0.0] * 7) is None]
    assert roomless.tight == len(gated) - len(few) > 0
    assert "%d with less room for the lid and the hand than a spot must have" % roomless.tight in roomless.says()
    assert rlo._thinned(list(range(10)), 48) == list(range(10))
    assert rlo._thinned(list(range(96)), 48) == list(range(0, 96, 2))
    # a spot offered before is not offered again, and what is set aside is passed over here too
    skip = {rlo._spot_key(straight[0])}
    aside = lambda d: d.xyz[:2] == straight[1].xyz[:2]  # noqa: E731
    got = [
        d
        for d, _t, _s in rlo.wider_candidates(
            ctx, bare, -0.07, [0.0] * 7, reach=lambda *a: None, skip=skip, aside=aside
        )
    ]
    assert straight[0].xyz not in [d.xyz for d in got if rlo._spot_lean(d) == 0.0]
    assert straight[1].xyz not in [d.xyz for d in got]
    # the run's time, asked before each reach check, ends the search
    asked = []
    stop = lambda: len(asked) >= 3  # noqa: E731
    reach = lambda c, d, q, seeds=(): asked.append(d) or "no"  # noqa: E731
    assert list(rlo.wider_candidates(ctx, bare, -0.07, [0.0] * 7, reach=reach, stop=stop)) == [] and len(asked) == 3
    # no map: no place on any table
    assert list(rlo.wider_candidates(ctx, None, -0.07, [0.0] * 7, reach=lambda *a: None)) == []


def test_a_place_with_something_standing_in_the_lids_way_to_it_is_passed_over(ctx, monkeypatch):
    """The lid's way to a wider spot, and to any spot from one it was left at, is the straight line
    from where the hand holds it, asked against what the map shows standing taller than the lid is
    carried: the planner is told nothing of what stands on the table, and a 'clear' spot's room holds
    the way from the box only. A wall between the hand and a place: passed over, counted, never a try."""
    from box_opening.perception.clear_table import TableMap
    from box_opening.runtime import approach

    chain = _Chain()  # its hand stands at [0.5, -0.4]
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    monkeypatch.setattr(rlo, "lid_spots", lambda *a, **k: ([], "none judged"))
    hand = (0.5, -0.4)
    wall_y = hand[1] + 0.25
    ctx.cpose = ContainerPose(xyz=(hand[0], hand[1] + 0.45, ctx.cpose.xyz[2]), yaw=0.0)  # the box past the wall
    # a table seen bare 1.2 m across round the hand, a wall 0.30 m tall right across it
    bare = _standing_ring(hand, 5.0, 6.0)
    _X, Y = bare.centres()
    tall = np.where(np.abs(Y - wall_y) < 0.021, 0.30, np.nan)
    walled = TableMap(bare.x0, bare.y0, bare.cell, tall, bare.seen, bare.off, bare.box_xy)

    def behind(d):
        return d.xyz[1] > wall_y

    passed = rlo.SpotsPassed()
    wide = [
        d for d, _t, _s in rlo.wider_candidates(ctx, walled, -0.07, [0.0] * 7, reach=lambda *a: None, passed=passed)
    ]
    assert wide and passed.blocked > 0 and not any(behind(d) for d in wide)
    assert "with something standing in the lid's way there" in passed.says()
    # the tiers ask it only of a carry that starts from a spot the lid was left at (`way`)
    tiers = [d for d, _t, _s in rlo.spot_candidates(ctx, walled, -0.07, [0.0] * 7, reach=lambda *a: None)]
    asked = [d for d, _t, _s in rlo.spot_candidates(ctx, walled, -0.07, [0.0] * 7, reach=lambda *a: None, way=True)]
    assert any(behind(d) for d in tiers) and asked and not any(behind(d) for d in asked)


def _leaning_grip(ctx, at_xy, lean_deg):
    """A chain whose hand holds the lid leaning `lean_deg` back toward the arm, facing `at_xy`."""
    from box_opening.perception.d405 import quat_to_mat

    return _HandAt(0.45, R=np.asarray(quat_to_mat(*rp.reach_quat(ctx.model, at_xy, lean_deg)), float))


@pytest.mark.parametrize("grip_lean, offered", [(0.0, False), (9.0, False), (11.0, True), (30.0, True)])
def test_the_hand_leans_past_20_deg_only_last_and_only_where_the_lid_still_lands_as_at_20(
    ctx, monkeypatch, grip_lean, offered
):
    """SETDOWN_LEAN_MAX_DEG: past every spot straight down and at SETDOWN_LEAN_DEG the hand leans as far
    as the press's own look pose does (reach_press.REACH_TILTS_DEG's first, 30 deg). 20 was chosen for
    how the lid lands — tilted 20 deg at most, its far edge falling 36 mm — and that is kept: a hand
    leaning 30 deg is offered only where the lid, level as the grip took it, lands tilted no more than
    20 (landing_tilt_deg): where the grip itself leaned 10 deg or more the same way, as it does over
    the far boxes that need this."""
    from box_opening.runtime import approach

    assert rlo.SETDOWN_LEAN_MAX_DEG == 30.0 == rp.REACH_TILTS_DEG[0] and rlo.SETDOWN_LEAN_DEG == 20.0
    bare = _bare(monkeypatch, ctx)
    spot = rlo._table_points(ctx, bare, -0.07)[0]
    chain = _leaning_grip(ctx, spot.xyz[:2], grip_lean)
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    deep = rlo.LeanSpot(xyz=spot.xyz, yaw=0.0, lean_deg=rlo.SETDOWN_LEAN_MAX_DEG)
    assert rlo.landing_tilt_deg(ctx, deep, [0.0] * 7) == pytest.approx(30.0 - grip_lean, abs=1e-3)
    asked = []

    def only_past_20(ctx_, d, q, seeds=()):
        asked.append(rlo._spot_lean(d))
        return None if rlo._spot_lean(d) > rlo.SETDOWN_LEAN_DEG else "no hand reaches its carry height"

    passed = rlo.SpotsPassed()
    got = next(rlo.wider_candidates(ctx, bare, -0.07, [0.0] * 7, reach=only_past_20, passed=passed), None)
    assert asked[0] == 0.0 and 20.0 in asked and asked == sorted(asked)  # straight down, then 20, and only then 30
    if not offered:
        assert got is None and 30.0 not in asked and passed.tilted > 0
        assert "where the hand leaning 30 deg would land the lid tilted more than 20" in passed.says()
        return
    drop, tier, says = got
    assert isinstance(drop, rlo.LeanSpot) and drop.lean_deg == 30.0
    assert rlo.landing_tilt_deg(ctx, drop, [0.0] * 7) <= 20.5
    assert "past every spot at 20 deg too: the hand leaning 30 deg" in says
    # ... and no tier of spot_candidates ever leans past 20
    assert all(
        rlo._spot_lean(d) <= 20.0
        for d, _t, _s in rlo.spot_candidates(ctx, bare, -0.07, [0.0] * 7, reach=lambda *a: None)
    )


class _HandAtQ(_Chain):
    """A chain whose tool stands at its first three joints' values (x, y, z), the hand leaning the
    fourth's degrees back toward the arm, facing `facing` (reach_press.reach_quat)."""

    def __init__(self, model, facing):
        super().__init__()
        self.model, self.facing = model, facing

    def fk(self, q):
        from box_opening.perception.d405 import quat_to_mat

        R = np.asarray(quat_to_mat(*rp.reach_quat(self.model, self.facing, float(q[3]))), float)
        return R, np.array([float(q[0]), float(q[1]), float(q[2])])


def test_a_carry_that_would_bring_the_lid_under_the_top_it_came_off_over_the_canister_is_refused(ctx, monkeypatch):
    """lid_low_over_box: leaning 30 deg the chair study's carry "put the lid below the rim over the
    canister" in 6 rows (SETDOWN_LEAN_DEG's note: why 20 was chosen), and a carry from one spot to the
    next may cross the box, which stands open by then. Anywhere on such a carry's way where the lid's
    disc stands over the box, its lowest point stays over the top it came off, or the carry is refused
    (plan_carry: asked of every carry to a hand leaning past 20 deg, and wherever `over_box` says)."""
    from conftest import leg as make_leg

    from box_opening.runtime import approach
    from box_opening.tasks.press_contact import pads_z
    from box_opening.tasks.press_demo import container_half

    m = ctx.model
    bx, by = float(ctx.cpose.xyz[0]), float(ctx.cpose.xyz[1])
    chain = _HandAtQ(m, (bx, by))
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    top = float(ctx.cpose.xyz[2]) + float(m.dims[2])
    lid_r, lid_h = 0.5 * max(m.lid_dims[:2]), float(m.lid_dims[2])
    held = [bx, by, 0.5, 0.0, 0.0, 0.0, 0.0]  # the lid hangs level in a hand straight down
    tool_over_pads = 0.5 - pads_z(chain, held)

    def at(x, y, low):
        """Joints with the level lid's lowest point `low` over the box's top, its centre at (x, y)."""
        return [x, y, top + low + lid_h - rlo.GRIP_BELOW_LID_M + tool_over_pads, 0.0, 0.0, 0.0, 0.0]

    # the lid hangs LID_HANG_M lower than the model's cap puts it (the 19 set-downs flown to their end met the
    # table 13 mm over the plan in the mean): every height here is asked of the lid that much lower. The
    # check had no margin at all (the review of 2026-11-19)
    hang = rlo.LID_HANG_M
    assert hang == pytest.approx(0.013)
    assert rlo.lid_low_over_box(ctx, [at(bx, by, 0.04), at(bx + 0.3, by, 0.04)], held) is None  # as a hover holds it
    assert rlo.lid_low_over_box(ctx, [at(bx, by, hang + 0.001)], held) is None
    assert "would pass 12 mm under the top it came off" in rlo.lid_low_over_box(ctx, [at(bx, by, 0.001)], held)
    why = rlo.lid_low_over_box(ctx, [at(bx + 0.3, by, 0.04), at(bx, by, hang - 0.010), at(bx - 0.3, by, 0.04)], held)
    assert why == "the lid's lowest point would pass 10 mm under the top it came off, over the open canister"
    # between its waypoints too: two of them clear of the box either side, the straight joint line between them over it
    low = hang - 0.010
    assert rlo.lid_low_over_box(ctx, [at(bx - 0.3, by, low), at(bx + 0.3, by, low)], held) == why
    edge = container_half(m) + lid_r
    assert rlo.lid_low_over_box(ctx, [at(bx + edge - 0.005, by, low)], held) is not None  # its rim over the box's
    assert rlo.lid_low_over_box(ctx, [at(bx + edge + 0.005, by, low)], held) is None  # beside the box: not asked
    # the lid's top as the fingers took it, where that stands higher than the cameras' top of the box
    ctx.lid_lifted = SimpleNamespace(q_grip=at(bx, by, 0.030 - lid_h))  # gripped with its top 30 mm over theirs
    assert rlo.lid_low_over_box(ctx, [at(bx, by, hang + 0.020)], held) is not None
    assert rlo.lid_low_over_box(ctx, [at(bx, by, hang + 0.031)], held) is None
    # ... or as the grip it is asked with takes it (a carry planned ahead of the lift: CarrySearch), not the lift's
    gripped, at_cams = at(bx, by, 0.030 - lid_h), at(bx, by, -lid_h)  # the lid's top 30 mm over the cameras', and at it
    assert rlo.lid_low_over_box(ctx, [at(bx, by, hang + 0.020)], held, q_grip=at_cams) is None
    ctx.lid_lifted = None
    assert rlo.lid_low_over_box(ctx, [at(bx, by, hang + 0.020)], held, q_grip=gripped) is not None
    # a hand leaning 30 deg: the lid, level as gripped, hangs its low edge lower. Where a leaning set-down
    # has the lid's lowest point meet a table at the height of the box's top (setdown_poses' own answer for
    # such a spot, over the box), that is exactly where this draws the line
    over = rlo.LeanSpot(xyz=(bx, by, top), yaw=0.0, lean_deg=30.0)
    _quat, contact, _hover = rlo.setdown_poses(ctx, over, held=held)
    assert rlo.lid_low_over_box(ctx, [[contact[0], contact[1], contact[2] + hang, 30.0, 0.0, 0.0, 0.0]], held) is None
    lower = [contact[0], contact[1], contact[2] + hang - 0.005, 30.0, 0.0, 0.0, 0.0]
    assert "would pass 5 mm under the top it came off" in rlo.lid_low_over_box(ctx, [lower], held)
    # plan_carry asks it of a hand leaning past 20 deg and wherever over_box says, and of no other carry
    monkeypatch.setattr(approach, "_chain", lambda: _Chain())
    cfg = load_press_demo(PINK)
    asked = []
    monkeypatch.setattr(
        rlo, "lid_low_over_box", lambda ctx_, pts, held_, q_grip=None: asked.append(list(held_)) or "too low"
    )

    def plan(ctx_, state, name, target, world, speed):
        lg = make_leg(name, start=list(state.joints), end=[v + 0.05 for v in state.joints], speed=speed, world=world[0])
        lg.target = target
        return lg, state

    monkeypatch.setattr(rp, "_plan_motion", plan)
    drop = ContainerPose(xyz=(0.40, -0.30, -0.07), yaw=0.0)
    q = [0.1] * 7
    carry, why = rlo.plan_carry(ctx, cfg, q, drop)
    assert carry is not None and why is None and asked == []  # no way, no over_box, no lean past 20 deg: not asked
    carry, why = rlo.plan_carry(ctx, cfg, q, rlo.LeanSpot(xyz=drop.xyz, yaw=0.0, lean_deg=20.0))
    assert carry is not None and asked == []
    # ... and where the planner's path is refused for it, the arm's own walk is tried before the spot is
    # refused (this chain has none)
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, held=[0.2] * 7, over_box=True)
    assert carry is None and why == "the carry (too low; walked: no turning walk modelled)" and asked == [[0.2] * 7]
    carry, why = rlo.plan_carry(ctx, cfg, q, rlo.LeanSpot(xyz=drop.xyz, yaw=0.0, lean_deg=30.0))
    assert carry is None and why == "the carry (too low; walked: no turning walk modelled)"
    assert asked[-1] == q  # held: where the carry starts


def test_from_a_spot_left_the_next_is_chosen_with_the_lid_as_the_grip_took_it_and_kept_off_the_canister(
    ctx, monkeypatch, tmp_path
):
    """The first carry begins where the clear ends, the hand as the grip had it: the lid hangs level
    there, and setdown_poses takes the carry's start for that. A carry from a spot the lid was left at
    begins with the hand as that set-down had it (turned to the spot, leaning): the joints the lid hangs
    level at are still the first carry's start (SpotSearch.held), handed to the reach checks and to
    plan_carry, with over_box: such a carry's way may cross the open canister."""
    real_plan, real_reach, plans, reaches = rlo.plan_carry, rlo.drop_reachable, [], []

    def plan(ctx_, cfg_, q, drop, **kw):
        plans.append((list(q), kw))
        return real_plan(ctx_, cfg_, q, drop, **kw)

    def reach(ctx_, drop, q, seeds=(), held=None, stands=None, q_grip=None):
        reaches.append((list(q), held, stands))
        return real_reach(ctx_, drop, q, seeds, held=held, stands=stands, q_grip=q_grip)

    monkeypatch.setattr(rlo, "plan_carry", plan)
    monkeypatch.setattr(rlo, "drop_reachable", reach)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["never", "met"]
    )
    assert code == 0 and len(plans) == 2
    clear_end = rec.legs["lid:clear"].goal_joints
    (q1, kw1), (q2, kw2) = plans
    # the first spot's: the planner's way first, its path asked with the lid as it hangs where the clear ends
    assert q1 == pytest.approx(clear_end) and kw1.keys() == {"way", "first"} and kw1["first"] is True
    assert kw1["way"].held == pytest.approx(clear_end) and kw1["way"].table_z == pytest.approx(TABLE_Z)
    assert kw1["way"].tmap is not None  # (the map that spot was chosen on)
    assert q2 != pytest.approx(q1) and kw2["over_box"] is True and kw2["held"] == pytest.approx(clear_end)
    # ... and asked what a later carry is asked (its own path's height and what stands under it, a leaning
    # hand's way down), the lid as the grip took it there too, over the table the set-down goes by
    way = kw2["way"]
    assert (
        isinstance(way, rlo.LaterWay) and way.held == pytest.approx(clear_end) and way.table_z == pytest.approx(TABLE_Z)
    )
    first = [(held, stands) for q, held, stands in reaches if q == pytest.approx(q1)]
    later = [(held, stands) for q, held, stands in reaches if q == pytest.approx(q2)]
    assert first and all(h is None and st is None for h, st in first)
    assert later and all(h == pytest.approx(clear_end) and st is not None for h, st in later)


def _no_other_spot_on_the_first_map(monkeypatch):
    """The tiers and the wider search give nothing for a carry from a spot left, on the first map they
    are asked about: the map in hand has no other spot. Returns the maps asked about, in order."""
    real, maps = rlo.spot_candidates, []

    def tiers(ctx_, tmap, *a, **k):
        if k.get("aside") is not None:
            if not any(tmap is seen for seen in maps):
                maps.append(tmap)
            if tmap is maps[0]:
                return iter(())
        return real(ctx_, tmap, *a, **k)

    real_wider = rlo.wider_candidates
    monkeypatch.setattr(rlo, "spot_candidates", tiers)
    monkeypatch.setattr(
        rlo,
        "wider_candidates",
        lambda ctx_, tmap, *a, **k: iter(()) if maps and tmap is maps[0] else real_wider(ctx_, tmap, *a, **k),
    )
    return maps


def test_where_the_map_in_hand_has_no_other_spot_the_lid_goes_back_on_the_box_with_no_wrist_look(
    ctx, monkeypatch, tmp_path, capsys
):
    """No other spot on the map in hand after a set-down felt no table: no spot is left to try, and the
    lid goes back on the box from over the spot it was left at — said with every spot it was taken to.
    No wrist look from where the arm stands (owner 2026-12-03): the scene camera's map is the one map.
    And after the lift the run stops once (choose_and_carry), never a second time."""
    _no_other_spot_on_the_first_map(monkeypatch)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, setdown=["never", "met"]
    )
    assert code == 1 and "place:open" not in rec.events and len(rec.setdowns) == 1
    assert _after_first_touch(rec) == [
        "lid:back-up",
        "lid:back-over",
        "lid:put-back",
        "lid:release",
        "lid:rise-off",
        "home",
    ]
    assert not [r for r in rows if r["leg"] in ("lid_look_again", "spot_look")]
    out = capsys.readouterr().out
    assert "PUT BACK: no table was felt under the lid (spot 1 at [" in out
    assert "and no other spot on the table the cameras measured has a carry that plans" in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")
    # after the lift: one stop, the carry refused, back on the box
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, refuse_carry=True, one_motion=False
    )
    assert code == 1 and rec.events.count("spot-stop") == 1


def test_on_run_1s_map_the_spots_after_the_first_are_all_on_the_measured_table_and_off_what_was_left(
    monkeypatch, capsys
):
    """Flatbot 2026-11-17 16:40 once more (its map, its extent, flatbot's bare arm from the joints the
    carry began at): where the first spot's set-down feels no table, what follows is never the spot
    that run let the lid go at, in front of the table's edge — every spot the tiers and the wider search
    offer has the whole lid on table the cameras measured, a lid's width from the spot left. Which
    spots there are at each lean is printed for the record: at 20 deg the hand reaches two, 4 cm apart,
    so the second spot is one the hand leans 30 deg to. (No body model here, and so no leaning hand's
    body asked of what stands: the run asks it, and three of these six are then no spot —
    test_on_run_1s_map_the_carry_to_every_further_spot_is_the_walk_where_the_joint_space_way_is_refused.)"""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import ArmChain

    chain = ArmChain(root="arm_mount", path=flatbot_urdf())
    ctx, tmap = _run1(monkeypatch, chain)
    monkeypatch.setattr(approach, "body_check", lambda: None, raising=False)
    q = flown.RUN1_Q_CLEAR
    first = next(rlo.spot_candidates(ctx, tmap, flown.RUN1_TABLE_Z, q))[0]
    search = rlo.SpotSearch(ctx, None, None, None, tmap, flown.RUN1_TABLE_Z, flown.RUN1_TABLE_Z, held=q)
    search.leave(first, "clear", "never", "the touch ended ...")
    common = dict(aside=search.aside, held=q)
    tiers = list(rlo.spot_candidates(ctx, tmap, flown.RUN1_TABLE_Z, q, way=True, **common))
    passed = rlo.SpotsPassed()
    wider = list(rlo.wider_candidates(ctx, tmap, flown.RUN1_TABLE_Z, q, passed=passed, **common))
    old = ContainerPose(xyz=(*flown.RUN1_SPOT, flown.RUN1_TABLE_Z), yaw=0.0)
    wide = max(ctx.model.lid_dims[:2])
    for d, _tier, _says in tiers + wider:
        assert rlo.spot_off_table(ctx, tmap, d, q) is None
        assert math.hypot(d.xyz[0] - first.xyz[0], d.xyz[1] - first.xyz[1]) >= wide
        assert math.hypot(d.xyz[0] - old.xyz[0], d.xyz[1] - old.xyz[1]) > 0.15
        assert rlo._spot_lean(d) <= 20.0 or rlo.landing_tilt_deg(ctx, d, q) <= 20.5
    with capsys.disabled():
        sys.stdout.write(
            "\nrun 1 replayed on flatbot's BARE arm, the first spot [%.2f, %.2f] (lean %.0f) left: the tiers then "
            "offer %d spot(s); the wider search %s (%s)\n"
            % (
                first.xyz[0],
                first.xyz[1],
                rlo._spot_lean(first),
                len(tiers),
                ", ".join(
                    "[%.2f, %.2f] %s lean %.0f" % (d.xyz[0], d.xyz[1], t, rlo._spot_lean(d)) for d, t, _s in wider
                )
                or "none",
                passed.says(),
            )
        )


def test_the_wider_search_and_the_second_look_never_take_the_time_the_way_back_to_the_box_needs(
    ctx, monkeypatch, tmp_path, capsys
):
    """The first spot's tiers are gone through whatever the run's clock says, as they always were. The
    wider search and the wrist's second look are work a run did not do before 2026-11-19, and with less
    left than a spot and the way back to the box take (31 s) they are not begun: the lid goes back on
    the box as it did, with the time that takes still in hand. The clock is asked before the wider
    search's own work, too: going through the table's places took 1-3 s before the first reach check
    asked it (the review of 2026-11-19)."""
    _budget(monkeypatch, 25.0)
    real, went = rlo._table_points, []
    monkeypatch.setattr(rlo, "_table_points", lambda *a, **k: went.append(1) or real(*a, **k))
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, refuse_carry=True
    )
    assert code == 1 and "lid:carry" not in rec.events and rec.events.count("spot-stop") == 1
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["refused"].count("IK_FAIL") == rlo.CARRY_TRIES  # the tiers' alone: no wider spot was asked for
    assert went == [] and spot["searched"] == ["the tiers"]  # ... and none of the table's places gone through
    out = capsys.readouterr().out
    assert "and no more of the table is looked at: the run's clock leaves no time for a spot found later" in out
    assert " s are left, they take 31)" in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")
    # ... and the node reads that last STOP as the lid put back, the arm home: recoverable. It said "the run's
    # time holds no spot", and the node read "holds" as the arm holding where it stopped (review of 2026-12-02, U4)
    from box_opening import node

    err = node.error_for("open_box", code, out.splitlines())
    assert (err.error_code, err.recoverable) == ("lid_put_back", True)


def test_a_spot_search_plans_to_no_spot_twice_and_each_search_has_its_own_carry_tries(ctx, monkeypatch, tmp_path):
    """SpotSearch.pick: the tiers' spots, CARRY_TRIES carries refused at most; then the wider search's,
    as many again (kept off the canister: plan_carry's over_box) — and no spot a carry was refused to
    is planned to a second time: the planner's answer from the same joints stands. No wrist look and
    no search once more after it (owner 2026-12-03)."""
    from box_opening.runtime.runner import Runner

    cfg = load_press_demo(PINK)
    ctx.model = ContainerModel.load(PINK)
    spots = [ContainerPose(xyz=(0.40 + 0.01 * k, -0.30, -0.07), yaw=0.0) for k in range(14)]
    planned, maps = [], []
    monkeypatch.setattr(rlo, "plan_carry", lambda ctx_, cfg_, q, d, **kw: (planned.append((d, kw)), (None, "no"))[1])

    def tiers(ctx_, tmap, *a, **k):
        maps.append(("the tiers", tmap))
        return iter([(d, "clear", "clear") for d in spots[:6]])

    def wider(ctx_, tmap, *a, **k):
        maps.append(("wider", tmap))
        return iter([(d, rlo.WHOLE_TABLE, "anywhere") for d in spots[4:]])

    monkeypatch.setattr(rlo, "spot_candidates", tiers)
    monkeypatch.setattr(rlo, "wider_candidates", wider)
    q = [float(v) for v in ctx.client.joints()]
    runner = Runner(ctx.client, log_dir=tmp_path)
    # the tiers, then wider, and nothing after
    search = rlo.SpotSearch(ctx, cfg, (None, None, None, None), runner, "map 1", -0.07, -0.07)
    got = search.pick(runner, q)
    assert got.carry is None and got.chosen is None and len(got.refused) == 2 * rlo.CARRY_TRIES == 8
    assert got.searched == ["the tiers", "wider"]
    assert maps == [("the tiers", "map 1"), ("wider", "map 1")]
    assert [d for d, _kw in planned] == spots[:8]  # four of the tiers', then the next four: none twice
    for _d, kw in planned[:4]:  # the first spot's tiers: the planner's way first, its path asked as every carry's
        assert kw.keys() == {"way", "first"} and kw["first"] is True and isinstance(kw["way"], rlo.LaterWay)
    for _d, kw in planned[4:]:  # the wider search's: off the canister, and asked what a later carry is
        assert kw["held"] is None and kw["over_box"] is True and isinstance(kw["way"], rlo.LaterWay)
    # a carry that plans ends the search there
    monkeypatch.setattr(rlo, "plan_carry", lambda ctx_, cfg_, q_, d, **kw: ("the carry", None))
    got = rlo.SpotSearch(ctx, cfg, (None, None, None, None), runner, "map 1", -0.07, -0.07).pick(runner, q)
    assert (got.carry, got.chosen, got.searched) == ("the carry", (spots[0], "clear", "clear"), ["the tiers"])


def test_a_spots_reach_is_judged_once_from_the_same_joints(ctx, monkeypatch):
    """_Reach keeps its own verdicts too: a spot asked about again in the same search (the tiers gone
    through once more after the wrist's look) is not solved again, and the lid's own joints (`held`)
    go to each check."""
    calls = []
    monkeypatch.setattr(
        rlo, "drop_reachable", lambda ctx_, d, q, seeds=(), held=None: calls.append((d, held)) or "no hand reaches it"
    )
    reach = rlo._Reach(held=[0.3] * 7)
    d = ContainerPose(xyz=(0.4, -0.3, -0.07), yaw=0.0)
    assert reach(ctx, d, [0.0] * 7) == "no hand reaches it" == reach(ctx, d, [0.0] * 7)
    assert calls == [(d, [0.3] * 7)] and len(reach.found) == 1


# ---- the fix round of 2026-11-19: what a carry after the first is asked, the leaning hand, "held" --------------


class _Dips(_HandAtQ):
    """_HandAtQ whose tool also sinks 0.2 m times the sine of pi times its fifth joint: between two
    waypoints at one height with that joint at 0 and 1, the straight joint line dips 0.2 m."""

    def fk(self, q):
        R, t = super().fk(q)
        return R, t - np.array([0.0, 0.0, 0.2 * math.sin(math.pi * float(q[4]))])


def _block(tmap, xy, tall, half=0.03):
    """`tmap` with a thing `tall` standing on the square of half-width `half` round `xy`."""
    from box_opening.perception.clear_table import TableMap

    X, Y = tmap.centres()
    on = (np.abs(X - xy[0]) <= half) & (np.abs(Y - xy[1]) <= half)
    return TableMap(
        tmap.x0, tmap.y0, tmap.cell, np.where(on, tall, tmap.tall), tmap.seen | on, tmap.off & ~on, tmap.box_xy
    )


def test_a_carry_after_the_first_is_asked_its_own_path_at_carry_height_over_the_table_and_what_stands_on_it(
    ctx, monkeypatch
):
    """lid_way_refusal (the review of 2026-11-19): the carry from one spot to the next crosses the table
    from a set-down's attitude, the planner's world holds no table, and a joint-space line between two
    hovers left the straight chord by 36-174 mm and sank up to 117 mm, to 80 mm over the table, on
    flatbot's URDF. Along the path as the arm flies it, between its waypoints too: the lid's lowest point
    never more than CARRY_SAG_M under the lower of its two ends, and nothing the map shows standing under
    the path it sweeps taller than the lid passes there (the lid LID_HANG_M lower than the model's cap)."""
    from box_opening.runtime import approach
    from box_opening.tasks.press_contact import pads_z

    m = ctx.model
    chain = _Dips(m, (0.6, 0.0))
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    table = -0.07
    lid_h = float(m.lid_dims[2])
    held = [0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]
    tool_over_pads = 0.5 - pads_z(chain, held)

    def at(x, y, over, dip=0.0):
        """Joints with the level lid's lowest point (the model's) `over` the table, its centre at (x, y)."""
        return [x, y, table + over + lid_h - rlo.GRIP_BELOW_LID_M + tool_over_pads, 0.0, dip, 0.0, 0.0]

    bare = _standing_ring((0.5, 0.0), 5.0, 6.0)
    a, b = (0.3, -0.3), (0.7, 0.3)
    # a straight line at carry height, as the arm's own walk between two hovers flies it
    level = [at(*a, 0.15), at(0.5, 0.0, 0.15), at(*b, 0.15)]
    assert rlo.lid_way_refusal(ctx, bare, level, held, table) is None
    # ... sinking no more than CARRY_SAG_M under its lower end on the way is still that carry
    assert rlo.CARRY_SAG_M == pytest.approx(0.010)
    assert rlo.lid_way_refusal(ctx, bare, [at(*a, 0.15), at(0.5, 0.0, 0.142), at(*b, 0.17)], held, table) is None
    why = rlo.lid_way_refusal(ctx, bare, [at(*a, 0.15), at(0.5, 0.0, 0.10), at(*b, 0.17)], held, table)
    assert why == "the lid would sink 50 mm under the height it is carried at on the way, to 87 mm over the table"
    # between its waypoints too: both at carry height, the joint line between them dipping 0.2 m
    why = rlo.lid_way_refusal(ctx, bare, [at(*a, 0.15), at(*b, 0.15, dip=1.0)], held, table)
    assert why is not None and why.startswith("the lid would sink 200 mm under the height it is carried at")
    assert len(rlo._path_states([at(*a, 0.15), at(*b, 0.15, dip=1.0)])) == 51  # no joint more than 0.02 rad a state
    # what stands under the path: taller than the lid passes there (it hangs 13 mm lower than the model's cap;
    # the map's own slack, 20 mm, on top), and only under the path it sweeps
    low_thing, tall_thing = _block(bare, (0.5, 0.0), 0.10), _block(bare, (0.5, 0.0), 0.13)
    assert rlo.lid_way_refusal(ctx, low_thing, level, held, table) is None  # 137 mm over the table, 37 over the thing
    why = rlo.lid_way_refusal(ctx, tall_thing, level, held, table)
    assert why is not None and "the lid would pass" in why and "the lid 137 mm over the table there" in why
    assert rlo.lid_way_refusal(ctx, _block(bare, (0.7, -0.3), 0.30), level, held, table) is None  # off the path
    # the hand over the lid too: something its camera would meet, far taller than the lid passes
    why = rlo.lid_way_refusal(ctx, _block(bare, (0.5, 0.12), 0.40), level, held, table)
    assert why is not None and "the wrist camera would pass" in why
    # the table the set-down goes by, where that stands higher than the cameras': less room over the thing
    assert rlo.lid_way_refusal(ctx, low_thing, level, held, table + 0.03) is not None
    assert rlo.lid_way_refusal(ctx, None, level, held, table) is None  # no map: the height alone


class _Walks(_Chain):
    """The fake chain with a walk that flies (straight to its end)."""

    def __init__(self):
        super().__init__()
        self.walks = []

    def walk(self, q0, xyz, quat, step_m=None, step_rad=None, max_step_rad=None):
        self.walks.append(list(xyz))
        return [list(q0), [v + 0.01 for v in q0]], None


def test_a_carry_after_the_first_is_the_arms_own_walk_first_and_the_planners_only_where_it_passes_the_same(
    ctx, monkeypatch, capsys
):
    """plan_carry with a LaterWay: the walk first — a straight line from hover to hover at their height —
    and the planner's path only where no walk flies, each asked the same (the canister, the carry's height,
    what stands under it); a spot neither is a way to is refused with both reasons; a leaning set-down's
    way down is asked too. And with no LaterWay, a planned carry refused for the canister is flown as the
    walk where that clears it, before the spot is refused: on 2026-11-17 16:40's map the joint-space way to
    every further spot brought the lid under the canister's top and the walk to each cleared it, and the
    refusal returned without trying it (the review of 2026-11-19)."""
    from conftest import leg as make_leg

    from box_opening.runtime import approach

    cfg = load_press_demo(PINK)
    chain = _Walks()
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    planned, paths, descents = [], [], []

    def plan(ctx_, state, name, target, world, speed):
        planned.append(name)
        lg = make_leg(name, start=list(state.joints), end=[v + 0.05 for v in state.joints], speed=speed, world=world[0])
        lg.target = target
        return lg, state

    monkeypatch.setattr(rp, "_plan_motion", plan)
    drop = ContainerPose(xyz=(0.40, -0.30, -0.07), yaw=0.0)
    q = [0.1] * 7

    class Way:
        refuse = {}  # how many points a refused path has -> why
        q_grip = None

        def path(self, pts):
            paths.append(len(pts))
            return self.refuse.get(len(pts))

        def descent(self, d, pts):
            descents.append((d, len(pts)))
            return self.refuse.get("descent")

    way = Way()
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, held=[0.2] * 7, way=way)
    assert (
        why is None and carry.legs[0].plan_free and planned == [] and len(chain.walks) == 1
    )  # the walk: no plan asked
    assert paths == [2] and descents == [(drop, 4)]  # its own path asked; the way down and the touch, 2 points each
    assert "the lid's way to [0.40, -0.30] is the arm's own walk, a straight line at the height it is carried at" in (
        capsys.readouterr().out
    )
    # the walk's path refused: the planner's, asked the same
    way.refuse = {2: "the lid would sink 40 mm"}
    paths.clear()
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, held=[0.2] * 7, way=way)
    assert carry is None and planned == ["lid:carry"] and paths == [2, 2]
    assert why == "the carry (walked: the lid would sink 40 mm; planned: the lid would sink 40 mm)"
    # ... and taken where it passes (this planner's path has as many points: told apart by the walk failing)
    way.refuse = {}
    monkeypatch.setattr(chain, "walk", lambda *a, **k: (None, "IK did not converge 40% of the way"))
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, held=[0.2] * 7, way=way)
    assert why is None and not carry.legs[0].plan_free
    assert "is the planner's (no walk flies: IK did not converge 40% of the way)" in capsys.readouterr().out
    # a planner that refuses: both said
    monkeypatch.setattr(
        rp, "_plan_motion", lambda *a: (_ for _ in ()).throw(RuntimeError("x: MotionGenStatus.IK_FAIL"))
    )
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, held=[0.2] * 7, way=way)
    assert (
        carry is None
        and why == "the carry (walked: IK did not converge 40% of the way; planned: MotionGenStatus.IK_FAIL)"
    )
    # a leaning set-down's way down refused
    monkeypatch.setattr(rp, "_plan_motion", plan)
    way.refuse = {"descent": "the hand leaning there would come 12 mm into what stands 150 mm tall"}
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, held=[0.2] * 7, way=way)
    assert (
        carry is None and why == "the set-down (the hand leaning there would come 12 mm into what stands 150 mm tall)"
    )
    # no LaterWay (a hand leaning past 20 deg; over_box): the planner's carry first, and where the canister
    # refuses it the walk before the spot is refused
    chain = _Walks()
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    asked = []
    monkeypatch.setattr(
        rlo,
        "lid_low_over_box",
        lambda ctx_, pts, held_, q_grip=None: asked.append(1) or (None if len(asked) > 1 else "too low"),
    )
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, held=[0.2] * 7, over_box=True)
    assert why is None and carry.legs[0].plan_free and len(asked) == 2 and len(chain.walks) == 1
    assert "the planner's carry is no way for the lid (too low): the arm's own walk instead" in capsys.readouterr().out


def _points(carry):
    """A Carry's legs and its retreat as the joint points they fly."""
    legs = [[list(p.positions) for p in lg.traj.points] for lg in carry.legs]
    return legs, [list(p) for p in carry.retreat]


def test_the_first_carry_is_the_planners_path_where_it_passes_what_every_carry_is_asked_and_the_walk_where_not(
    ctx, monkeypatch, capsys
):
    """plan_carry with a LaterWay and `first` (the first spot's own carry): the planner's path first, as it
    has been flown, asked what every carry is (the canister, its height all the way and what stands under
    it). Where it passes, the very trajectory flown without the checks flies, point for point, and the walk
    is not tried; where it does not, the arm's own walk, asked the same; where neither passes, the spot is
    refused with both reasons. The walk that stands in for a planner's path that swings wide, or that
    the planner refused for its limit margin, is asked the same. Every point of the planner's path is
    asked, not its ends alone; the canister with the grip the way carries. The first spot's set-down is
    not asked a leaning hand's way down."""
    import copy

    from conftest import leg as make_leg

    from box_opening.runtime import approach

    cfg = load_press_demo(PINK)
    chain = _Walks()
    monkeypatch.setattr(approach, "_chain", lambda: chain)

    def plan(ctx_, state, name, target, world, speed):
        """The planner's path: three points, its middle half way (joint_1 at q + 0.025)."""
        lg = make_leg(name, start=list(state.joints), end=[v + 0.05 for v in state.joints], speed=speed, world=world[0])
        mid = copy.deepcopy(lg.traj.points[0])
        mid.positions = [v + 0.025 for v in state.joints]
        lg.traj.points.insert(1, mid)
        lg.target = target
        return lg, state

    monkeypatch.setattr(rp, "_plan_motion", plan)
    drop = ContainerPose(xyz=(0.40, -0.30, -0.07), yaw=0.0)
    q = [0.1] * 7
    walk_end, planned_end, planned_mid = 0.11, 0.15, 0.125  # (the fake walk's end joints, and the fake planner's)
    box, paths, descents, grips = {}, [], [], []

    def low(ctx_, pts, held, q_grip=None):
        grips.append(q_grip)
        return box.get(round(pts[-1][0], 3))

    monkeypatch.setattr(rlo, "lid_low_over_box", low)

    class Way:
        refuse = {}  # the path's last joint_1 -> why; or any point's of the path's middle (planned_mid)
        q_grip = [0.3] * 7

        def path(self, pts):
            paths.append(round(pts[-1][0], 3))
            for p in pts:
                if round(p[0], 3) in self.refuse and (p is pts[-1] or round(p[0], 3) == planned_mid):
                    return self.refuse[round(p[0], 3)]
            return None

        def descent(self, d, pts):
            descents.append(d)
            return "the hand leaning there would come 12 mm into what stands"

    way = Way()
    as_flown, why = rlo.plan_carry(ctx, cfg, q, drop)  # the first carry as it has been flown: nothing asked
    assert why is None and paths == []
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, way=way, first=True)
    assert why is None and not carry.legs[0].plan_free and chain.walks == []
    assert _points(carry) == _points(as_flown) and paths == [planned_end]  # asked, and the same trajectory flies
    assert len(carry.legs[0].traj.points) == 3 and grips == [[0.3] * 7]  # the canister with the way's grip
    assert descents == [] and "the lid's way to" not in capsys.readouterr().out
    # a path whose middle sinks, its two ends at carry height: asked of all its points, and walked
    way.refuse = {planned_mid: "the lid would sink 30 mm under the height it is carried at on the way"}
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, way=way, first=True)
    assert why is None and carry.legs[0].plan_free and len(chain.walks) == 1
    way.refuse, paths[:], chain.walks[:] = {}, [], []
    # its path sinks over the canister: the walk, asked the same, and the run says so
    box[planned_end] = "the lid's lowest point would pass 30 mm under the top it came off, over the open canister"
    paths.clear()
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, way=way, first=True)
    assert why is None and carry.legs[0].plan_free and len(chain.walks) == 1 and paths == [walk_end]
    assert (
        "the planner's carry is no way for the lid (the lid's lowest point would pass 30 mm under the top it came "
        "off, over the open canister): the arm's own walk instead"
    ) in capsys.readouterr().out
    # ... the walk sinking too: the spot refused with both reasons
    way.refuse = {walk_end: "the lid would sink 40 mm under the height it is carried at on the way"}
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, way=way, first=True)
    assert carry is None and why == (
        "the carry (the lid's lowest point would pass 30 mm under the top it came off, over the open canister; "
        "walked: the lid would sink 40 mm under the height it is carried at on the way)"
    )
    # its path passes something the map shows standing: the same, the walk where that passes, else refused
    box.clear()
    stands = "the lid would pass 25 mm inside what it must keep from what stands near [0.45, -0.20]"
    way.refuse = {planned_end: stands}
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, way=way, first=True)
    assert why is None and carry.legs[0].plan_free
    way.refuse = {planned_end: stands, walk_end: stands}
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, way=way, first=True)
    assert carry is None and why == "the carry (%s; walked: %s)" % (stands, stands)
    # a planner's path that swings wide: the walk instead, as it has been — and the walk asked the same
    way.refuse, paths[:] = {}, []
    monkeypatch.setattr(rlo, "sanity_violations", lambda traj, margin: ["arm_joint_2 0.444 rad against 0.444"])
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, way=way, first=True)
    assert why is None and carry.legs[0].plan_free and paths == [walk_end]
    way.refuse = {walk_end: stands}
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, way=way, first=True)
    swung = "the planner's carry swings wide (arm_joint_2 0.444 rad against 0.444)"
    assert carry is None and why == "the carry (%s; walked: %s)" % (swung, stands)
    monkeypatch.setattr(rlo, "sanity_violations", lambda traj, margin: [])
    # a carry the planner refuses for its limit margin: walked, as it has been, and the walk asked the same
    margin = RuntimeError("planning failed for lid:carry: MotionGenStatus.START_IN_LIMIT_MARGIN")
    monkeypatch.setattr(rp, "_plan_motion", lambda *a: (_ for _ in ()).throw(margin))
    way.refuse, paths[:] = {}, []
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, way=way, first=True)
    assert why is None and carry.legs[0].plan_free and paths == [walk_end]
    way.refuse = {walk_end: stands}
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, way=way, first=True)
    assert carry is None and why.startswith("the carry (")
    assert why.endswith("START_IN_LIMIT_MARGIN; walked: %s)" % stands)
    monkeypatch.setattr(rp, "_plan_motion", plan)
    # a carry after the first, the same checks: the walk first, as ever, and its set-down's way down asked
    way.refuse, paths[:] = {}, []
    carry, why = rlo.plan_carry(ctx, cfg, q, drop, way=way)
    assert carry is None and why.startswith("the set-down (") and paths == [walk_end] and descents == [drop]
    # the table every carry's way is asked over: the higher of the cameras' and the set-down's (the less room)
    assert rlo.LaterWay.over(ctx, None, 0.20, 0.23, q).table_z == pytest.approx(0.23)
    assert rlo.LaterWay.over(ctx, None, 0.23, 0.20, q).table_z == pytest.approx(0.23)
    assert rlo.LaterWay.over(ctx, None, 0.20, None, q).table_z == pytest.approx(0.20)


# flatbot's own robot file from the forearm out: the collision spheres of the forearm, the wrist's two links,
# the bracelet and the 2F-85, copied 2026-11-19 from the file its planner and its body check read on the robot
# (config/robots/flatbot_fwd8_cams1117/curobo/robot.yaml of its deployment). The tests of what the hand's own
# body is asked stood on test_body's STOCK_HAND, which has no sphere on either wrist link, and so pinned an
# accept/refuse line the robot does not have: the wrist is most of what leans arm-side (the review of 2026-11-19).
FLATBOT_ARM_END = """robot_cfg:
  kinematics:
    base_link: arm_mount
    collision_sphere_buffer: 0.005
    collision_spheres:
      arm_forearm_link:
      - {center: [0.0, 0.0, 0.0], radius: 0.06}
      - {center: [0.0, -0.06, 0.0], radius: 0.058}
      - {center: [0.0, -0.12, 0.0], radius: 0.058}
      - {center: [0.0, -0.17, 0.0], radius: 0.055}
      arm_spherical_wrist_1_link:
      - {center: [0.0, 0.0, 0.0], radius: 0.06}
      - {center: [0.0, 0.0, -0.085], radius: 0.06}
      arm_spherical_wrist_2_link:
      - {center: [0.0, 0.0, 0.0], radius: 0.055}
      - {center: [0.0, -0.085, 0.0], radius: 0.055}
      arm_bracelet_link:
      - {center: [0.0, 0.0, -0.045], radius: 0.045}
      - {center: [0.0, -0.05, -0.045], radius: 0.045}
      - {center: [0.045, 0.0, -0.05], radius: 0.036}
      arm_robotiq_85_base_link:
      - {center: [0.0, 0.0, 0.04], radius: 0.04}
      - {center: [0.0, 0.0, 0.055], radius: 0.042}
      - {center: [3.2e-05, 0.04, 0.06], radius: 0.032}
      - {center: [-3.2e-05, -0.04, 0.06], radius: 0.032}
      - {center: [-0.04, 3.2e-05, 0.06], radius: 0.032}
      - {center: [0.04, -3.2e-05, 0.06], radius: 0.032}
      - {center: [0.0, 0.0, 0.078], radius: 0.035}
      - {center: [3.6e-05, 0.045, 0.1], radius: 0.026}
      - {center: [-3.6e-05, -0.045, 0.1], radius: 0.026}
      - {center: [-0.045, 3.6e-05, 0.1], radius: 0.026}
      - {center: [0.045, -3.6e-05, 0.1], radius: 0.026}
      - {center: [3.6e-05, 0.045, 0.13], radius: 0.022}
      - {center: [-3.6e-05, -0.045, 0.13], radius: 0.022}
      - {center: [-0.045, 3.6e-05, 0.13], radius: 0.022}
      - {center: [0.045, -3.6e-05, 0.13], radius: 0.022}
      - {center: [3.6e-05, 0.045, 0.145], radius: 0.018}
      - {center: [-3.6e-05, -0.045, 0.145], radius: 0.018}
      - {center: [-0.045, 3.6e-05, 0.145], radius: 0.018}
      - {center: [0.045, -3.6e-05, 0.145], radius: 0.018}
      arm_robotiq_85_left_finger_link:
      - {center: [-0.010026, -4.3e-05, 0.019663], radius: 0.03}
      arm_robotiq_85_left_finger_tip_link:
      - {center: [-0.021578, -3.8e-05, 0.031998], radius: 0.02}
      arm_robotiq_85_right_finger_link:
      - {center: [0.010026, 4.1e-05, 0.019663], radius: 0.03}
      arm_robotiq_85_right_finger_tip_link:
      - {center: [0.021578, 3.7e-05, 0.031998], radius: 0.02}
"""


def _body_on(chain, tmp_path, monkeypatch, robot=FLATBOT_ARM_END):
    """flatbot's body model on `chain` (`robot`: its robot file's spheres, flatbot's own from the forearm
    out; this checkout's hand spheres), no chair: what approach.body_check() hands the run on the robot."""
    from pathlib import Path

    import test_body as tb

    from box_opening.runtime import approach, body

    pkg = Path(__file__).resolve().parents[1]
    model = body.load(
        tb._model_files(tmp_path, [("far", (5.0, 5.0, 5.0), (0.1, 0.1, 0.1))], robot=robot),
        robot_body=pkg / "config" / "robot_body.yaml",
    )
    bd = model.check_for(chain, flatbot_urdf(), "arm_mount")
    monkeypatch.setattr(approach, "body_check", lambda: bd, raising=False)
    monkeypatch.setattr(rlo, "_HAND_MODEL_SAID", set())  # (what a run says once of its body model: each test's own)
    return bd


def _leaning_down(ctx, chain, lean, xy):
    """A leaning set-down where run 1's box and table stood: (the spot, the joint line down to its touch's
    end from the hover, the unit vector from the arm to the spot)."""
    q, table = list(flown.RUN1_Q_CLEAR), flown.RUN1_TABLE_Z
    d = rlo.LeanSpot(xyz=(xy[0], xy[1], table), yaw=0.0, lean_deg=lean)
    quat, contact, hover = rlo.setdown_poses(ctx, d, held=q)
    qh = chain.nearest_solution(q, hover, quat, seeds=())
    down, _why = chain.straight_line(qh, [contact[0], contact[1], contact[2] - rlo.SETDOWN_PAST_M], quat)
    assert down is not None
    return d, down, np.array(xy) / math.hypot(*xy)


@pytest.mark.parametrize(
    "lean, xy, back_mm, tall, link",
    [
        (30.0, (0.87, 0.03), 120, 0.20, "arm_spherical_wrist_2_link"),
        (30.0, (0.87, 0.03), 250, 0.30, "arm_spherical_wrist_1_link"),  # only the wrist's first link reaches it
        (20.0, (0.74, -0.338), 110, 0.20, "arm_spherical_wrist_2_link"),
        (20.0, (0.74, -0.338), 250, 0.30, "arm_spherical_wrist_1_link"),
    ],
)
def test_a_leaning_hand_is_held_out_of_what_stands_arm_side_of_its_spot_by_its_own_body(
    monkeypatch, tmp_path, lean, xy, back_mm, tall, link
):
    """The gate's hand (clear_table.HAND_PARTS) is a hand straight down: two rectangles over the spot.
    Leaning back toward the arm the hand's body stands arm-side of the spot, and the rectangles stay where
    they were. Where the box and the table of 2026-11-17 16:40 stood, with flatbot's arm and flatbot's own
    spheres of the wrist and hand (the reviews of 2026-11-19, measured again): a thing 6 cm square standing
    11-25 cm arm-side of the lid's middle — the gate takes the spot, and the wrist comes 28-53 mm into it
    (20 cm tall 110-120 mm back: the wrist's second link, 38 mm at 20 deg and 48 at 30; 30 cm tall 250 mm
    back, which nothing but the wrist's first link reaches: 28 and 53). hand_into_standing asks the body
    model's spheres of the hand and wrist at the set-down's own joints, all the way down: that spot is
    refused; the same spot with nothing standing there, or with a 12 cm thing 200 mm back, is not; and with
    no body model nothing can tell, which is itself the refusal."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import ArmChain

    chain = ArmChain(root="arm_mount", path=flatbot_urdf())
    ctx, _map = _run1(monkeypatch, chain)
    tmap = _standing_ring(flown.RUN1_BOX_XY, 5.0, 6.0)  # that run's box and table, seen bare 1.2 m across
    bd = _body_on(chain, tmp_path, monkeypatch)
    links, missing = rlo._hand_links(bd)
    assert missing == [] and "arm_forearm_link" not in links
    assert links >= {
        "arm_spherical_wrist_1_link",
        "arm_spherical_wrist_2_link",
        "arm_bracelet_link",
        "arm_robotiq_85_base_link",
        "arm_end_effector_link",
    }
    q, table = list(flown.RUN1_Q_CLEAR), flown.RUN1_TABLE_Z
    d, down, u = _leaning_down(ctx, chain, lean, xy)
    thing = _block(tmap, tuple(np.array(xy) - 0.001 * back_mm * u), tall)
    assert rlo.spot_off_table(ctx, thing, d, q) is None  # the gate, a hand straight down: it takes the spot
    why = rlo.hand_into_standing(ctx, thing, down, table)
    assert why is not None and why.startswith("the hand leaning there would come ")
    assert " mm into what stands %d mm tall" % (1000 * tall) in why and "(%s; 20 mm is kept)" % link in why
    assert rlo.hand_into_standing(ctx, tmap, down, table) is None  # nothing standing there: the spot is taken
    low = _block(tmap, tuple(np.array(xy) - 0.200 * u), 0.12)  # ... nor with a 12 cm thing 200 mm arm-side
    assert rlo.spot_off_table(ctx, low, d, q) is None and rlo.hand_into_standing(ctx, low, down, table) is None
    way = rlo.LaterWay(ctx, thing, table, q)
    assert way.descent(d, down) == why
    assert way.descent(ContainerPose(xyz=d.xyz, yaw=0.0), down) is None  # a hand straight down is the gate's own
    # the reach check of a later spot asks it (drop_reachable's `stands`), and plan_carry of the lines it flies
    assert rlo.drop_reachable(ctx, d, q, stands=way.descent) == why
    assert rlo.drop_reachable(ctx, d, q) is None
    monkeypatch.setattr(approach, "body_check", lambda: None, raising=False)
    assert rlo.hand_into_standing(ctx, tmap, down, table) == (
        "no body model of the hand to hold it, leaning, out of what stands by the spot"
    )


def test_a_body_model_with_no_spheres_on_the_wrist_is_no_model_of_the_hand_for_the_lids_further_spots(
    monkeypatch, tmp_path, capsys
):
    """A Body knows only the links its sphere file names. With a file that gives the wrist's two links no
    sphere (test_body's STOCK_HAND: the forearm, the bracelet, the 2F-85) the check of a leaning hand asked
    the bracelet and the gripper and passed whatever the wrist came into: a 30 cm thing 250 mm arm-side of a
    30 deg spot was taken with the wrist's centre line 3 mm from it — the same thing flatbot's own file
    refuses by 53 mm (the second review of 2026-11-19). Such a model is no body model for what is asked of
    the hand past the first spot: no leaning set-down is taken (the refusal says what the file lacks), a
    later carry is asked of the lid and a top-down hand alone, and the run says so, once."""
    import test_body as tb

    from box_opening.runtime.kinematics import ArmChain

    chain = ArmChain(root="arm_mount", path=flatbot_urdf())
    ctx, _map = _run1(monkeypatch, chain)
    bare = _standing_ring(flown.RUN1_BOX_XY, 5.0, 6.0)
    q, table = list(flown.RUN1_Q_CLEAR), flown.RUN1_TABLE_Z
    d, down, u = _leaning_down(ctx, chain, 30.0, (0.87, 0.03))
    thing = _block(bare, tuple(np.array((0.87, 0.03)) - 0.250 * u), 0.30)
    (tmp_path / "own").mkdir()
    (tmp_path / "stock").mkdir()
    _body_on(chain, tmp_path / "own", monkeypatch)
    assert " mm into what stands 300 mm tall" in rlo.hand_into_standing(ctx, thing, down, table)
    capsys.readouterr()
    bd = _body_on(chain, tmp_path / "stock", monkeypatch, robot=tb.STOCK_HAND)
    links, missing = rlo._hand_links(bd)
    assert missing == ["the wrist's first link", "the wrist's second link"]
    assert "arm_bracelet_link" in links and "arm_spherical_wrist_1_link" not in links
    lacks = "the body model has no spheres on the wrist's first link or the wrist's second link"
    refusal = lacks + ": no model of the hand to hold it, leaning, out of what stands by the spot"
    assert rlo.hand_into_standing(ctx, thing, down, table) == refusal
    assert rlo.hand_into_standing(ctx, bare, down, table) == refusal  # nothing standing: still no model of it
    way = rlo.LaterWay(ctx, thing, table, q)
    assert way.descent(d, down) == refusal and rlo.drop_reachable(ctx, d, q, stands=way.descent) == refusal
    # a carry is asked by the checks that need no model of the hand: this one of the hand's body is not made
    assert rlo.hand_way_refusal(ctx, thing, down, table) is None
    out = capsys.readouterr().out
    assert out.count(lacks) == 1  # said once, however often it was asked
    assert "no leaning set-down is taken past the first spot's own" in out
    # a body that does not say what moves its links, or on an arm of fewer joints than a wrist has: none of it
    assert rlo._hand_links(SimpleNamespace()) == (
        set(),
        ["the wrist's first link", "the wrist's second link", "the hand"],
    )
    paths = {"hand": [(None, None, 0, 0), (None, None, 1, 1)]}
    assert rlo._hand_links(SimpleNamespace(paths=paths, index={"a": 0, "b": 1}))[1] == [
        "the wrist's first link",
        "the wrist's second link",
        "the hand",
    ]


def test_on_run_1s_map_the_carry_to_every_further_spot_is_the_walk_where_the_joint_space_way_is_refused(
    ctx, monkeypatch, tmp_path, capsys
):
    """Flatbot 2026-11-17 16:40's map, its arm, the lid as gripped there, from the hover over the first
    spot once it is left. The planner is stood in for by a joint-space line to the next hover (no planner
    offline). To every further spot the search offers, that line sinks 25-26 mm under the height it is
    carried at; the arm's own walk to each does not, the lid 173 mm over the table all the way and the
    hand's own body clear of what stands, and plan_carry flies the walk (the review of 2026-11-19). It
    brought the lid 23-26 mm under the top it came off too, over the open canister, while the hovers went by
    the cameras' top, 23 mm under the lid's top as the fingers took it: since 2026-11-30 they go by that
    (box_top_z), and the canister alone no longer refuses it. And the
    further spots are fewer than they were: three of the six the first version offered had the leaning
    hand come down within a finger of what stands 55-65 mm tall beside them. Replayed under the strict spot
    rules it was written for (the liberal ones of 2026-12-04 offer this map 19 more, nearer, spots: another test's)."""
    from conftest import leg as make_leg

    from box_opening.perception import clear_table

    monkeypatch.setattr(rlo, "LIBERAL_SPOTS", False)
    monkeypatch.setattr(rlo, "NO_LAND_CLEAR_M", rlo.NEAREST_CLEAR_M)
    monkeypatch.setattr(clear_table, "UNSEEN_REFUSES", True)

    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import ArmChain

    chain = ArmChain(root="arm_mount", path=flatbot_urdf())
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    _body_on(chain, tmp_path, monkeypatch)
    ctx.model = ContainerModel.load(PINK)
    ctx.cpose = ContainerPose(xyz=(*flown.RUN1_BOX_XY, flown.RUN1_TABLE_Z), yaw=0.0)
    ctx.worlds.table_extent = flown.RUN1_EXTENT
    ctx.held_xy = None
    ctx.lid_lifted = SimpleNamespace(q_grip=flown.RUN1_Q_GRIP)
    tmap, table, q = flown.run1_map(), flown.RUN1_TABLE_Z, list(flown.RUN1_Q_CLEAR)
    cfg = load_press_demo(PINK)
    first = next(rlo.spot_candidates(ctx, tmap, table, q))[0]
    quat1, _contact1, hover1 = rlo.setdown_poses(ctx, first, held=q)
    q1 = [float(v) for v in chain.nearest_solution(q, hover1, quat1, seeds=())]
    search = rlo.SpotSearch(ctx, cfg, None, None, tmap, table, table, held=q)
    search.leave(first, "clear", "never", "the touch ended ...")
    way = search.way(q)
    reach = rlo._Reach(held=q, stands=way.descent)
    common = dict(aside=search.aside, held=q, reach=reach)
    spots = list(rlo.spot_candidates(ctx, tmap, table, q1, way=True, **common))
    spots += list(rlo.wider_candidates(ctx, tmap, table, q1, **common))
    assert 1 <= len(spots) <= 5 and all(rlo._spot_lean(d) == 30.0 for d, _t, _s in spots)
    assert sum("the hand leaning there would come" in (why or "") for why, _took in reach.found.values()) >= 1
    lines = []

    def joint_line(ctx_, state, name, target, world, speed):
        """The planner's stand-in: the straight joint line to the nearest solution of the goal pose."""
        goal = chain.nearest_solution(list(state.joints), target[1], target[2], seeds=())
        lg = make_leg(name, start=list(state.joints), end=[float(v) for v in goal], speed=speed, world=world[0])
        lg.target = target
        lines.append([list(state.joints), [float(v) for v in goal]])
        return lg, state

    monkeypatch.setattr(rp, "_plan_motion", joint_line)
    said = []
    for d, tier, _says in spots:
        # the joint-space way, asked alone: refused for the height it sinks to; the canister alone (no `way`:
        # no carry the run plans goes without one) does not refuse it, from hovers over the lid's top as held
        carry, why = rlo.plan_carry(ctx, cfg, q1, d, held=q)
        assert lines and rlo.lid_low_over_box(ctx, lines[-1], q) is None
        assert "the lid would sink" in rlo.lid_way_refusal(ctx, tmap, lines[-1], q, table)
        assert why is None and not carry.legs[0].plan_free
        # the carry a later spot is planned with: the walk first, the planner not asked at all
        n = len(lines)
        carry, why = rlo.plan_carry(ctx, cfg, q1, d, held=q, over_box=True, way=way)
        assert why is None and carry.legs[0].plan_free and len(lines) == n
        walked = [list(p.positions) for p in carry.legs[0].traj.points]
        assert rlo.lid_low_over_box(ctx, walked, q) is None and rlo.lid_way_refusal(ctx, tmap, walked, q, table) is None
        assert rlo.hand_way_refusal(ctx, tmap, walked, table) is None  # the hand's own body, all along it
        _xy, low = rlo._lid_along(ctx, rlo._path_states(walked), q)
        said.append(
            "[%.2f, %.2f] %s lean %.0f: walked, the lid %.0f mm over the table at the least (the joint-space way: %s)"
            % (
                d.xyz[0],
                d.xyz[1],
                tier,
                rlo._spot_lean(d),
                1000 * (low.min() - table),
                rlo.lid_low_over_box(ctx, lines[-1], q),
            )
        )
    with capsys.disabled():
        sys.stdout.write(
            "\nrun 1 replayed on flatbot's BARE arm with its hand's body, from over the first spot: %s\n"
            % "; ".join(said)
        )


def _run1130(ctx, monkeypatch):
    """Flatbot 2026-11-30 17:56 offline (flown.RUN1130_*): flatbot's URDF, the pink canister where the aim put it
    (its top the aim's, 0.248), the table and the fix the scene camera measured (0.135; the lid's top 102.6 mm
    over it), the knob held where that run's fingers held it, and the lift plan_lift plans from there, on ctx as
    the lid's (ctx.lid_lifted). The planner is stood in for by the straight joint line to the nearest IK of its
    goal (no planner offline). Returns (the chain, the press config, the fix, the run's room map, the lift)."""
    from conftest import leg as make_leg

    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import ArmChain, mat_to_quat_xyzw

    chain = ArmChain(root="arm_mount", path=flatbot_urdf())
    monkeypatch.setattr(approach, "_chain", lambda: chain)
    ctx.model = ContainerModel.load(PINK)
    ctx.cpose = ContainerPose(xyz=(*flown.RUN1130_BOX_XY, flown.RUN1130_TOP_Z - float(ctx.model.dims[2])), yaw=0.0)
    ctx.worlds.table_extent = flown.RUN1130_EXTENT
    ctx.worlds.table_top_z = flown.RUN1130_TABLE_Z
    ctx.held_xy = None  # the press held nothing
    ctx.contact_pad = rlo.CONTACT_SHIFT_PAD_M
    fix = SimpleNamespace(top_xyz=flown.RUN1130_FIX_TOP, table_z_scene=flown.RUN1130_TABLE_Z, rough=False)

    def joint_line(ctx_, state, name, target, world, speed):
        goal = chain.nearest_solution(list(state.joints), target[1], target[2], seeds=())
        if goal is None:
            raise RuntimeError("planning failed for %s: MotionGenStatus.IK_FAIL" % name)
        lg = make_leg(name, start=list(state.joints), end=[float(v) for v in goal], speed=speed, world=world[0])
        lg.target = target
        return lg, state

    monkeypatch.setattr(rp, "_plan_motion", joint_line)
    cfg = load_press_demo(PINK)
    quat = [float(v) for v in mat_to_quat_xyzw(np.asarray(chain.fk(flown.RUN1130_Q_GRIP)[0], float))]
    lift, why = rlo.plan_lift(ctx, cfg, flown.RUN1130_Q_GRIP, quat)
    assert why is None
    ctx.lid_lifted = lift
    return chain, cfg, fix, flown.run1130_map(), lift


def test_2026_11_30s_lid_is_carried_over_the_box_where_the_fingers_held_it_and_the_carry_plans(ctx, monkeypatch):
    """Flatbot 2026-11-30 17:56 replayed (_run1130). The fingers held the lid's top 39 mm over where the aim put
    it, and the set-down's table is moved by the same touch, 49 mm to 0.184. What a carry is ASKED was in that
    frame already (the canister: the lid's top as gripped; what stands: on the moved table), but the heights a
    carry was MADE at went by the aim's top: replayed as the run flew, every spot near [0.65, 0.0] was refused
    both ways it said — each hover held the lid's lowest point 92 mm over the moved table, 11 mm under the top it
    came off, the way to it sinking 4-10 mm under that top over the canister; and the clear ended with the lid
    117 mm over the table, 19 mm over the canister's 98 mm on the map, inside the 20 mm a lid keeps over what
    stands (44-46 mm inside what it must keep). The hover's floor and the clear now go by the box's top as the
    arm holds the lid (box_top_z): the clear ends with the lid 161 mm over that table, each hover holds the lid
    CARRY_CLEAR_M + GRIP_BELOW_LID_M over the top it came off (29 mm with its hang), and the carry to a clear
    spot near [0.65, 0.0] plans — the arm's own walk at the hover's height where the planner's joint line sinks
    more than CARRY_SAG_M — the lid never under 125 mm over the table on the way."""
    from box_opening.perception import clear_table
    from box_opening.primitives.core import CARRY_CLEAR_M, Place, tcp_z

    chain, cfg, fix, tmap, lift = _run1130(ctx, monkeypatch)
    table = flown.RUN1130_TABLE_Z
    spot_z, moved = rlo.setdown_table_z(ctx, table, fix)
    assert spot_z == pytest.approx(0.1844, abs=5e-4) and moved == pytest.approx(0.0494, abs=5e-4)
    top = rlo.box_top_z(ctx)
    assert top == pytest.approx(rlo._gripped_lid_top(chain, flown.RUN1130_Q_GRIP)) == pytest.approx(0.287, abs=5e-4)
    assert top - flown.RUN1130_TOP_Z == pytest.approx(0.039, abs=1e-3)
    canister = max(mm for (i, j), mm in flown.RUN1130_TALL_MM.items() if 38 <= i <= 46 and 39 <= j <= 46) / 1000.0
    assert canister == pytest.approx(0.0983)
    # where the clear ends, and the carry starts: the lid's lowest point well over the canister on the map
    q = [float(v) for v in lift.legs[-1].traj.points[-1].positions]
    _xy, low = rlo._lid_along(ctx, [q], q)
    assert 1000 * (low[0] - spot_z) == pytest.approx(161, abs=2) and low[0] - spot_z > canister + clear_table.UP_SLACK_M
    search = rlo.SpotSearch(ctx, cfg, None, None, tmap, table, spot_z, held=q)
    way = search.way(q)
    assert way.table_z == pytest.approx(spot_z)
    lid_h = float(ctx.model.lid_dims[2])
    for xy in ((0.65, -0.01), (0.62, 0.02), (0.65, 0.0)):
        d = ContainerPose(xyz=(*xy, spot_z), yaw=0.0)
        _quat, contact, hover = rlo.setdown_poses(ctx, d, held=q)
        assert hover[2] == pytest.approx(tcp_z(top + lid_h + CARRY_CLEAR_M))  # the floor over the lid's top as held
        assert hover == pytest.approx(Place.hover_for(ctx, contact, top))
        assert Place.hover_for(ctx, contact)[2] < hover[2] - 0.035  # the aim's top alone: as it flew
        carry, why = rlo.plan_carry(ctx, cfg, q, d, way=way, first=True)
        assert why is None
        pts = [list(p.positions) for p in carry.legs[0].traj.points]
        assert rlo.lid_low_over_box(ctx, pts, q) is None and way.path(pts) is None
        _xy, low = rlo._lid_along(ctx, rlo._path_states(pts), q)
        assert low.min() - spot_z > 0.125


def test_2026_11_30s_refusals_still_stand_where_the_lid_really_is_that_low_over_the_canister(ctx, monkeypatch):
    """What refused 2026-11-30 17:56's carries still refuses a lid as low as they said, in the arm's own frame.
    From the lift's top, the lid's lowest point 105 mm over the table the touch moved — 7 mm over the canister's
    98 mm on the map, as that run's walk took it to 117 mm, inside the 20 mm a lid keeps over what stands — the
    carry to the same spot is refused as the run said it, inside what it must keep from what stands by the box,
    planned and walked; and a lid brought over the canister 20 mm lower than the lift's top is refused for
    passing under the top it came off. That top is the lid's as the fingers took it, not the aim's 39 mm under
    it: by the aim's alone the same lid would pass. (From where that run's clear ended, the lid 121 mm over
    the table, the walk to the hover over the lid's top as held now rises all the way and is not refused.)"""
    from box_opening.runtime.kinematics import mat_to_quat_xyzw

    chain, cfg, fix, tmap, lift = _run1130(ctx, monkeypatch)
    spot_z, _moved = rlo.setdown_table_z(ctx, flown.RUN1130_TABLE_Z, fix)
    q = [float(v) for v in lift.q_top]
    _xy, low = rlo._lid_along(ctx, [q], q)
    assert 1000 * (low[0] - spot_z) == pytest.approx(105, abs=1.5)
    way = rlo.SpotSearch(ctx, cfg, None, None, tmap, flown.RUN1130_TABLE_Z, spot_z, held=q).way(q)
    d = ContainerPose(xyz=(0.65, -0.01, spot_z), yaw=0.0)
    carry, why = rlo.plan_carry(ctx, cfg, q, d, way=way, first=True)
    assert carry is None and why.startswith("the carry (")
    planned, walked = why.split("; walked: ")
    assert "inside what it must keep from what stands near" in walked
    assert "under the top it came off, over the open canister" in planned  # the planner's joint line: the canister
    # over the canister, 20 mm under the lift's top: the lid's lowest point 18 mm under the top it came off
    R, t = chain.fk(lift.q_top)
    quat = [float(v) for v in mat_to_quat_xyzw(np.asarray(R, float))]
    down, _why = chain.straight_line(lift.q_top, [float(t[0]), float(t[1]), float(t[2]) - 0.020], quat)
    assert down is not None
    why = rlo.lid_low_over_box(ctx, down, lift.q_top)
    assert why == "the lid's lowest point would pass 18 mm under the top it came off, over the open canister"
    ctx.lid_lifted = None  # the aim's top alone: 39 mm lower
    assert rlo.lid_low_over_box(ctx, down, lift.q_top) is None


# ---- after "held": the wrist's look, the hand's footprint, the same height twice ------------------------------


class _HeldAt(_Felt):
    """A set-down's watch that felt something hold the lid up `above_mm` over where the plan has the table."""

    def __init__(self, above_mm):
        super().__init__("held")
        self.above_mm = float(above_mm)

    def refusal(self):
        return ("held", "something held the lid up %.0f mm over where the plan has it meet the table" % self.above_mm)

    def record(self):
        return dict(super().record(), above_top_mm=self.above_mm)


def test_where_something_held_the_lid_up_the_hands_footprint_is_set_aside_with_the_lids(ctx, monkeypatch):
    """SpotSearch.aside after a "held": something stands at that spot which the map did not show, and no
    part of the next lid or hand may come down over the footprint that was left there — the lid's disc
    and the hand's (HAND_REACH_M round where its tool stood: the wrist camera's corner, 99 mm, whichever
    way the hand is turned next). The lid's width alone let the next spot lie rim to rim with whatever
    held the lid, 108 mm away for a 105 mm lid (the review of 2026-11-19). After a "never" the lid's own
    footprint is what is set aside, as it was. A leaning hand stands arm-side of the lid's middle, and
    its footprint with it."""
    from box_opening.runtime import approach

    monkeypatch.setattr(approach, "_chain", lambda: _Chain())
    wide, reach = _lid_wide(ctx), rlo.HAND_REACH_M
    lid_r = 0.5 * wide
    assert reach == pytest.approx(0.0986, abs=1e-4) and 0.10 <= wide <= 0.105

    def at(x, y=0.0, lean=0.0):
        d = ContainerPose(xyz=(0.5 + x, y, -0.07), yaw=0.0)
        return d if not lean else rlo.LeanSpot(xyz=d.xyz, yaw=0.0, lean_deg=lean)

    never = rlo.SpotSearch(ctx, None, None, None, None, -0.07, -0.07)
    never.leave(at(0.0), "clear", "never", "nothing felt")
    assert never.left[0].hand_xy == pytest.approx((0.5, 0.0))  # a hand straight down: over the lid's middle
    assert never.aside(at(wide - 0.001)) and not never.aside(at(wide + 0.001))  # the lid's own width, as before
    held = rlo.SpotSearch(ctx, None, None, None, None, -0.07, -0.07)
    held.leave(at(0.0), "clear", "held", "something held the lid up", above_m=0.06)
    # two hands straight down: neither's farthest corner over the other's footprint
    assert held.aside(at(wide + 0.003))  # rim to rim with what held the lid: where the next spot lay before
    assert held.aside(at(2 * reach - 0.002)) and not held.aside(at(2 * reach + 0.002))
    assert held.aside(at(0.0, 2 * reach - 0.002)) and not held.aside(at(0.0, -2 * reach - 0.002))
    # a leaning hand stands arm-side of its lid (here 60 mm toward -x): the footprint left goes with it, and
    # the next spot's own hand is where ITS tool will stand
    real = rlo.setdown_poses

    def poses(ctx_, d, held=None):
        if rlo._spot_lean(d):
            return None, (d.xyz[0] - 0.06, d.xyz[1], 0.2), None
        return real(ctx_, d, held=held)

    monkeypatch.setattr(rlo, "setdown_poses", poses)
    lean = rlo.SpotSearch(ctx, None, None, None, None, -0.07, -0.07, held=[0.0] * 7)
    lean.leave(at(0.0, lean=20.0), "clear", "held", "something held the lid up", above_m=0.06)
    assert lean.left[0].hand_xy == pytest.approx((0.44, 0.0))
    far, arm_side = 2 * reach + 0.002, -(0.06 + 2 * reach)
    assert not lean.aside(at(far - 0.04))  # past the lid's far rim: 159 mm from the lid, 219 from where the hand stood
    assert lean.aside(at(arm_side + 0.002)) and not lean.aside(at(arm_side - 0.002))  # arm-side: from the hand
    # ... a next spot the hand leans to, its tool 60 mm arm-side of it: that hand's disc off the lid's that was left
    edge = lid_r + reach + 0.06
    assert lean.aside(at(edge - 0.002, lean=20.0)) and not lean.aside(at(edge + 0.002, lean=20.0))


def test_two_set_downs_held_up_at_the_same_height_are_the_table_itself_and_no_third_spot_is_pressed_on(
    ctx, monkeypatch, tmp_path, capsys
):
    """Something the map did not show held the lid up at one spot, and at the next, a hand's width away
    and looked at by the wrist in between, something held it up at the same height (within SAME_HELD_M,
    15 mm): that is probably the table itself, standing higher than the run has it. Each such set-down
    presses 12-16 mm into what it met before it is told from the table, and going on would press on it
    spot after spot, up to SETDOWN_SPOTS times (the review of 2026-11-19): the run does not. It says so
    — on the console, in the run's record (lid_spot_left.same_height_as) — and takes the lid back to the
    box. The lid is not let go on what held it: nothing the run has says where the table is but the plan
    that put it 60 mm lower."""
    assert rlo.SAME_HELD_M == pytest.approx(0.015)
    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0)],
        extent=ROOMY,
        scene=_table(),
        setdown=[_HeldAt(60.0), _HeldAt(72.0), "met"],
    )
    assert code == 1 and "place:open" not in rec.events and [how for _d, how in rec.setdowns] == ["held", "held"]
    after = _after_first_touch(rec)
    second = after.index("place:touch")
    assert after[:second] == ["lid:back-up", "lid:carry", "place:down"]  # no look before spot 2
    # from the second touch's end straight back: up, over the box, down onto it, and home — no third spot
    assert after[second + 1 :] == [
        "lid:back-up",
        "lid:back-over",
        "lid:put-back",
        "lid:release",
        "lid:rise-off",
        "home",
    ]
    one, two = (r for r in rows if r["leg"] == "lid_spot_left")
    assert (one["verdict"], one["above_mm"], one["same_height_as"], one["next"]) == ("held", 60.0, None, "another spot")
    assert (two["verdict"], two["above_mm"], two["same_height_as"], two["next"]) == ("held", 72.0, 1, "the box")
    assert "probably the table itself, standing higher than the run has it" in two["why_the_box"]
    out = capsys.readouterr().out
    assert (
        "no other spot is tried: something held the lid up at the same height at two spots, +60 mm from where the "
        "plan has the table at spot 1 and +72 mm at spot 2: that is probably the table itself"
    ) in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")
    # the flight view reads those lines of the run's own
    view = _flight_view(out, code)
    i = _view_line(view, r" *\d+ SET DOWN  FAIL  spot 2 \(\d+ cm from the box\): something held the lid up, lid kept")
    assert view[i - 1].endswith("SET DOWN  FAIL  spot 1: something held the lid up, lid kept")
    assert view[i + 1] == (
        "             next  carrying the lid back to the box (held up at the same height twice: probably the "
        "table, higher than planned)"
    )
    assert view[i + 2] == "             next  putting the lid back on the box"
    assert view[i + 3].endswith("PUT BACK  ok    lid back on the box, arm home")
    assert "lid: on the box" in view[-1]


def test_set_downs_held_up_at_different_heights_are_different_things_and_the_lid_goes_on(
    ctx, monkeypatch, tmp_path, capsys
):
    """Held up 60 mm over the plan at one spot and 90 mm at the next: two things the map did not show,
    not the table. The wrist looks after each, and the lid goes on to a third spot, a hand's width from
    both, where it meets the table and is let go."""
    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0)],
        extent=ROOMY,
        scene=_table(),
        setdown=[_HeldAt(60.0), _HeldAt(90.0), "met"],
    )
    assert code == 0 and [how for _d, how in rec.setdowns] == ["held", "held", "met"]
    assert _after_first_touch(rec) == ["lid:back-up", *CARRY, "lid:back-up", *CARRY, *HOME]
    assert not [r for r in rows if r["leg"] == "lid_look_again"]  # no wrist look between them (2026-12-03)
    assert [r["same_height_as"] for r in rows if r["leg"] == "lid_spot_left"] == [None, None]
    (a, _), (b, _), (c, _) = rec.setdowns
    for p, q in ((a, b), (a, c), (b, c)):
        assert math.hypot(p.xyz[0] - q.xyz[0], p.xyz[1] - q.xyz[1]) >= 2 * rlo.HAND_REACH_M - 1e-9
    out = capsys.readouterr().out
    view = _flight_view(out, code)
    i = _view_line(view, r" *\d+ SET DOWN  ok    spot 3 \(\d+ cm from the box\): let go where the lid met the table")
    assert "SET DOWN  FAIL  spot 2 (" in view[i - 1] and "SET DOWN  FAIL  spot 1: " in view[i - 2]
    assert view[-1].startswith(
        "RESULT  DONE — box open, lid on the table (spot 3: no table felt at 2 before), arm home"
    )


# ---- the run's own console lines, read by the flight view ------------------------------------------------------


def _flight_view(out, code, **how):
    """The flight view's lines (box_opening/flight_view.py) for a run whose console said `out`, ended `code`."""
    from box_opening.flight_view import FlightView

    lines = []
    view = FlightView(write=lines.append, clock=lambda: 0.0)
    view.start()
    for text in out.splitlines():
        view.feed(text)
    view.finish(code, **how)
    return lines


def _view_line(view, pattern):
    """Which of the flight view's lines is the one that reads `pattern` (a regular expression of the whole line)."""
    import re

    (i,) = (k for k, line in enumerate(view) if re.fullmatch(pattern, line))
    return i


# ---- what a carry after the first is asked, in the run ---------------------------------------------------------


def _once_a_spot_is_left(monkeypatch, then=lambda: None):
    """A list that is empty until the run's first spot is left (another_spot entered; `then()` called there)."""
    later, real = [], rlo.another_spot

    def another(*a, **k):
        later.append(1)
        then()
        return real(*a, **k)

    monkeypatch.setattr(rlo, "another_spot", another)
    return later


def _put_back_as_before(monkeypatch, later):
    """The stubs that refuse every path once a spot is left (`later`, _once_a_spot_is_left's) stand down for the
    put-back: its way back over the box is asked what every carry is (put_lid_back, the review of 2026-12-02), and
    with them it would be refused too. These tests are of the next spot's carry."""
    real = rlo.put_lid_back

    def back(*a, **k):
        later.clear()
        return real(*a, **k)

    monkeypatch.setattr(rlo, "put_lid_back", back)


def test_in_the_run_the_lids_straight_way_from_a_spot_left_is_asked_of_every_next_spot(
    ctx, monkeypatch, tmp_path, capsys
):
    """From a spot the lid was left at, something the map shows standing in the lid's straight way to
    every other spot: each is passed over before its reach is asked or a carry planned (_offers' `way`,
    which SpotSearch.pick hands the tiers of every spot after the first — nothing but a unit test of
    _offers held that, and the run asking nothing of the way passed every test: the review of
    2026-11-19), the run says so, and the lid goes back on the box. The first spot's own way is the
    room's, judged from the box, as it was."""
    real = rlo.clear_table.carry_clearance_fast
    later = _once_a_spot_is_left(monkeypatch)

    def way(tmap, a, b, *rest, **kw):
        if later:
            return -0.05, "the lid", (float(b[0]), float(b[1]))
        return real(tmap, a, b, *rest, **kw)

    monkeypatch.setattr(rlo.clear_table, "carry_clearance_fast", way)
    _put_back_as_before(monkeypatch, later)
    checks = _later_reach(monkeypatch, None)
    plans = _later_plans(monkeypatch)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["never", "met"]
    )
    assert code == 1 and len(rec.setdowns) == 1 and "place:open" not in rec.events
    assert checks == [] and plans == []  # no spot was a try
    spots = [r for r in rows if r["leg"] == "lid_spot"]
    assert spots[0]["table"]["blocked"] in (None, 0) and spots[1]["table"]["blocked"] > 0
    out = capsys.readouterr().out
    assert "%d with something standing in the lid's way there" % spots[1]["table"]["blocked"] in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")


def test_in_the_run_every_carry_is_asked_the_canister_and_its_own_path_the_first_too(
    ctx, monkeypatch, tmp_path, capsys
):
    """What plan_carry asks of a carry's own path — the canister under it (lid_low_over_box), its height
    all the way and what stands under it (lid_way_refusal) — is asked of every carry the run plans, the
    first spot's too (of 22 recorded first carries 4 would not have passed: three sank 12-59 mm on the
    way, one passed something standing). Here the first spot's path passes and flies; every later
    carry's path would sink: none is flown, each spot's refusal says so, and the lid goes back on the box."""
    later = _once_a_spot_is_left(monkeypatch)
    asked = {"first box": 0, "first way": 0, "box": 0, "way": 0}

    def low(ctx_, pts, held, q_grip=None):
        asked["box" if later else "first box"] += 1
        return None

    def sinks(ctx_, tmap, pts, held, table_z):
        if not later:
            asked["first way"] += 1
            return None
        asked["way"] += 1
        return "the lid would sink 40 mm under the height it is carried at on the way, to 110 mm over the table"

    monkeypatch.setattr(rlo, "lid_low_over_box", low)
    monkeypatch.setattr(rlo, "lid_way_refusal", sinks)
    _put_back_as_before(monkeypatch, later)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["never", "met"]
    )
    assert code == 1 and len(rec.setdowns) == 1 and "place:open" not in rec.events
    assert asked["first box"] >= 1 and asked["first way"] == asked["first box"]
    assert asked["box"] >= 1 and asked["way"] == asked["box"]
    spots = [r for r in rows if r["leg"] == "lid_spot"]
    assert spots[0]["xyz"] is not None and not spots[0]["refused"] and spots[1]["xyz"] is None
    # this arm has no walk: said, with why the planner's own path is no way either
    assert (
        "the carry (walked: no turning walk modelled; planned: the lid would sink 40 mm under the height it is "
        "carried at on the way, to 110 mm over the table)"
    ) in spots[1]["refused"]
    out = capsys.readouterr().out
    assert "and no other spot on the table the cameras measured has a carry that plans" in out
    assert out.rstrip().endswith("the lid is back on the box, and the arm is home")


SINKS = "the lid would sink 40 mm under the height it is carried at on the way, to 110 mm over the table"
# the first carry refused for it on this arm, which has no walk
FIRST_SINKS = "the carry (%s; walked: no turning walk modelled)" % SINKS


def _first_paths_sink(monkeypatch, sink):
    """lid_way_refusal answers SINKS where `sink(n)` says so of the n-th path it is asked (from 0), else
    passes it. Returns the paths asked, each with whether the spot look had been taken when it was."""
    asked, looked = [], []

    def sinks(ctx_, tmap, pts, held, table_z):
        asked.append(bool(looked))
        return SINKS if sink(len(asked) - 1, bool(looked)) else None

    monkeypatch.setattr(rlo, "lid_way_refusal", sinks)
    return asked, lambda: looked.append(1)


def test_in_the_run_a_first_spot_planned_ahead_whose_path_sinks_is_refused_and_the_next_is_planned_ahead(
    ctx, monkeypatch, tmp_path
):
    """The first spot's carry planned ahead, while the hand comes down to the knob (CarrySearch, on the
    map the spot was chosen on): its path sinks on the way, and this arm has no walk. That spot is
    refused, with both reasons, and the next one's carry is planned ahead and flies as one motion with
    the close and the lift."""
    asked, _look = _first_paths_sink(monkeypatch, lambda n, looked: n == 0)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY)
    assert code == 0 and "spot-stop" not in rec.events and len(asked) == 2
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["refused"].endswith("]: " + FIRST_SINKS) and spot["refused"].count("]: ") == 1  # that one spot
    first = [float(v) for v in spot["refused"][1 : spot["refused"].index("]")].split(", ")]
    assert spot["xyz"][:2] != pytest.approx(first)  # the next spot, flown
    assert spot["xyz"] == pytest.approx(list(rec.setdowns[0][0].xyz), abs=1e-4)


def test_in_the_run_no_first_carry_that_passes_ahead_is_the_lift_alone_and_after_it_the_next_spot_where_one_sinks(
    ctx, monkeypatch, tmp_path, capsys
):
    """Every first carry planned ahead sinks on the way (the grip's lookahead's, then the lift's): no
    carry is planned ahead, and the lift and the clear fly alone, as where none was. After the spot look
    the first spot's carry sinks too: that spot is refused with both reasons and the next is tried; its
    carry passes and the lid goes down there."""
    asked, look = _first_paths_sink(monkeypatch, lambda n, looked: not looked or asked.count(True) == 1)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, at_spot_stop=look
    )
    assert code == 0 and rec.events[rec.events.index("lid:clear") + 1 :] == ["spot-stop", *CARRY, *HOME]
    assert asked.count(False) >= 2 and asked.count(True) == 2  # both lookaheads asked; after the look, two spots
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["ahead"]["flown"] is False and FIRST_SINKS in spot["ahead"]["why"]
    assert spot["refused"].endswith("]: " + FIRST_SINKS) and spot["refused"].count("]: ") == 1  # one spot refused
    assert "no spot whose carry and home both plan was found while the hand came down" in capsys.readouterr().out


@pytest.mark.parametrize(
    "aims, knuckle",
    [([(BUTTON, 0.4), (UP, 9.0)], KNOB_ON), ([(BUTTON, 0.4), (UP, 9.0), (REGRIP, 9.0)], [AIR, KNOB_ON])],
    ids=["first grip", "second grip"],
)
def test_in_the_run_the_carry_planned_ahead_is_asked_the_canister_under_the_lid_as_its_own_grip_takes_it(
    ctx, monkeypatch, tmp_path, aims, knuckle
):
    """The canister's floor is the lid's top as the fingers take it, where that stands over the cameras'
    top of the box (lid_low_over_box). The carry that flies merged with the close and the lift is planned
    before that close, while ctx.lid_lifted is nothing (a first grip) or the last attempt's lift (a second
    grip, the lid 10 mm lower): it is asked with the grip it is planned for, the one the lid is then lifted
    from, as the same carry would be after the lift."""
    real_low, real_top = rlo.lid_low_over_box, rlo._gripped_lid_top
    floors, inside = [], []

    def low(ctx_, pts, held, q_grip=None):
        floors.append(None)  # (the cameras' top alone, unless the gripped top is asked)
        inside.append(1)
        try:
            return real_low(ctx_, pts, held, q_grip=q_grip)
        finally:
            inside.pop()

    def top(chain, q_grip):
        if inside:
            floors[-1] = [float(v) for v in q_grip]
        return real_top(chain, q_grip)

    monkeypatch.setattr(rlo, "lid_low_over_box", low)
    monkeypatch.setattr(rlo, "_gripped_lid_top", top)
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, aims, knuckle=knuckle)
    assert code == 0 and "spot-stop" not in rec.events  # the carry planned ahead flew with the close and lift
    assert floors and floors[-1] == pytest.approx(ctx.lid_lifted.q_grip)  # the grip the lid was lifted from


def test_in_the_run_a_first_carry_planned_ahead_that_passed_flies_after_the_lift_and_is_not_asked_again(
    ctx, monkeypatch, tmp_path
):
    """The carry planned while the lift flies (carry_ahead) is asked what every carry is, there; reused
    after the lift — the arm within the drift gate of where it was planned from, the spot chosen its own
    — it flies as planned, not planned or asked again (carry_refusal asks it the body check's boxes alone)."""
    asked, look = _first_paths_sink(monkeypatch, lambda n, looked: False)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, at_spot_stop=look, one_motion=False
    )
    assert code == 0 and "spot-stop" in rec.events and len(rec.setdowns) == 1
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    assert spot["ahead"]["flown"] is True
    assert asked == [False]  # asked once, while the lift flew; not after the look
    assert [name for name, _at in rec.plans].count("lid:carry") == 1


def test_in_the_run_the_lid_goes_from_spot_to_spot_by_the_arms_own_walk_where_one_flies(
    ctx, monkeypatch, tmp_path, capsys
):
    """From a spot the lid was left at, the carry to the next is the arm's own walk — a straight line
    from hover to hover at their height, in the carry walk's steps — where one flies: the planner, which
    knows no table, is not asked for a carry again. Where none flies (every other run of these tests: the
    fake arm has no walk) the planner's path is taken only once it has passed the same checks, and the
    run says which it was."""
    chain = _WalksBack()
    _once_a_spot_is_left(monkeypatch, then=lambda: setattr(chain, "walk_ok", True))
    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0)],
        chain=chain,
        extent=ROOMY,
        scene=_table(),
        setdown=["never", "met"],
    )
    assert code == 0 and len(rec.setdowns) == 2
    assert _after_first_touch(rec) == ["lid:back-up", *CARRY, *HOME]
    touch = rec.events.index("place:touch")
    carries = [before for name, before in rec.plans if name == "lid:carry"]
    assert carries and all(before <= touch for before in carries)  # the first spot's alone: none planned after it
    ((_quat, step_m, step_rad),) = chain.walked
    assert (step_m, step_rad) == (rlo.CARRY_WALK_STEP_M, rlo.CARRY_WALK_STEP_RAD)
    second = rec.setdowns[1][0]
    out = capsys.readouterr().out
    assert (
        "the lid's way to [%.2f, %.2f] is the arm's own walk, a straight line at the height it is carried at"
        % (second.xyz[0], second.xyz[1])
    ) in out
    # ... and with no walk, the planner's, said so
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["never", "met"]
    )
    assert code == 0
    assert "is the planner's (no walk flies: no turning walk modelled): it keeps the carry's height" in (
        capsys.readouterr().out
    )


def test_the_flight_view_reads_the_runs_own_lines_from_spot_to_spot(ctx, monkeypatch, tmp_path, capsys):
    """The flight view reads the run's console by pattern (flight_view.py), and its tests feed it lines
    typed into them: a word changed in the run's line and the view goes quiet with every test green (the
    review of 2026-11-19). Here the lines are the run's own, as _full_flow's run prints them: a first
    spot that feels no table, a second that takes the lid; and the same run cut by the engine's budget —
    with the lid on its way to spot 2, and while the next spot was still being chosen."""
    code, rec, _chain, _rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), setdown=["never", "met"]
    )
    out = capsys.readouterr().out
    assert code == 0
    view = _flight_view(out, code)
    i = _view_line(view, r" *\d+ SET DOWN  FAIL  spot 1: no table felt, lid kept")
    assert (
        _view_line(view, r" *\d+ SET DOWN  ok    spot 2 \(\d+ cm from the box\): let go where the lid met the table")
        == i + 1
    )
    assert view[-1].startswith(
        "RESULT  DONE — box open, lid on the table (spot 2: no table felt at 1 before), arm home"
    )
    # cut by the budget with the carry to spot 2 in flight: the console as far as that carry's own line
    lines = out.splitlines()
    (flies,) = (k for k, line in enumerate(lines) if line.startswith("[press_demo] SPOT 2, ONE MOTION: "))
    cut = _flight_view("\n".join(lines[: flies + 1]), 130, timed_out=True, held=True)
    j = _view_line(cut, r" *\d+ CARRY     FAIL  stopped: the run took too long, the lid on its way to spot 2")
    assert cut[j - 1].endswith("SET DOWN  FAIL  spot 1: no table felt, lid kept")
    assert cut[j + 1].startswith("RESULT  FAILED at step") and "(CARRY)" in cut[j + 1]
    assert "lid: in the hand" in cut[-1]
    # ... and cut while the next spot was being chosen: as far as the line that left spot 1
    (left,) = (k for k, line in enumerate(lines) if line.startswith("[press_demo] SET-DOWN: no table felt at spot 1"))
    cut = _flight_view("\n".join(lines[: left + 1]), 130, timed_out=True, held=True)
    j = _view_line(cut, r" *\d+ SET DOWN  FAIL  stopped: the run took too long, the next spot for the lid being chosen")
    assert cut[j - 1].endswith("SET DOWN  FAIL  spot 1: no table felt, lid kept") and "lid: in the hand" in cut[-1]


class _OneSphereBody:
    """A body model with one sphere on a hand link, where joints (x, y, z, ...) put it; one on each link of
    the wrist, half a metre over it; and one on the forearm, under the table (runtime/body.Body's
    spheres_at, paths and index, as reach_lid_off asks them)."""

    index = {"joint_%d" % k: k for k in range(7)}
    paths = {
        "hand": [(None, None, k, k) for k in range(7)],
        "wrist_2": [(None, None, k, k) for k in range(6)],
        "wrist_1": [(None, None, k, k) for k in range(5)],
        "forearm": [(None, None, k, k) for k in range(4)],
    }

    def __init__(self, radius=0.05):
        self.radius = radius

    def spheres_at(self, q):
        x, y, z = float(q[0]), float(q[1]), float(q[2])
        centres = np.array([[x, y, z], [x, y, z + 0.5], [x, y, z + 0.6], [x, y, -1.0]])
        return centres, np.array([self.radius, 0.01, 0.01, 0.5]), ["hand", "wrist_2", "wrist_1", "forearm"]


def test_a_carry_after_the_first_keeps_the_hands_own_body_out_of_what_stands_along_its_way(ctx, monkeypatch):
    """lid_way_refusal asks the lid's disc and a hand straight down over it. From one set-down's attitude
    to the next the hand leans and turns on the way, and its body is not over the lid: hand_way_refusal
    asks the body model's own spheres of the hand and wrist, all along the path as the arm flies it
    (between its waypoints too), by the margin a leaning set-down's hand keeps. A LaterWay asks both of
    every carry (path). Only the hand's and the wrist's links are asked (the forearm's sphere here stands
    under the table all the way); with no body model the lid's own check stands alone."""
    from box_opening.runtime import approach

    body = _OneSphereBody()
    monkeypatch.setattr(approach, "body_check", lambda: body, raising=False)
    monkeypatch.setattr(approach, "_chain", lambda: _HandAtQ(ctx.model, (0.6, 0.0)))
    assert rlo._hand_links(body) == ({"hand", "wrist_1", "wrist_2"}, [])
    table = -0.07
    bare = _standing_ring((0.5, 0.0), 5.0, 6.0)
    post = _block(bare, (0.5, 0.0), 0.30, half=0.011)  # 4 cm square, 0.30 m tall
    a, b = [0.2, 0.2, table + 0.40, 0, 0, 0, 0], [0.8, 0.2, table + 0.40, 0, 0, 0, 0]
    assert rlo.hand_way_refusal(ctx, bare, [a, b], table) is None  # nothing stands
    assert rlo.hand_way_refusal(ctx, post, [a, b], table) is None  # 0.19 m beside the post all the way
    # both ends clear of it and the straight joint line between them through it: asked between the waypoints
    a, b = [0.2, 0.0, table + 0.25, 0, 0, 0, 0], [0.8, 0.0, table + 0.25, 0, 0, 0, 0]
    why = rlo.hand_way_refusal(ctx, post, [a, b], table)
    assert why is not None and why.startswith("the hand would pass 50 mm into what stands 300 mm tall at [0.")
    assert why.endswith("(hand; 20 mm is kept) on the way")

    # over its top by less than is kept, and by more
    def over(mm):
        z = table + 0.35 + 0.001 * mm
        return [[0.2, 0.0, z, 0, 0, 0, 0], [0.8, 0.0, z, 0, 0, 0, 0]]

    assert "would pass within 10 mm of what stands 300 mm tall" in rlo.hand_way_refusal(ctx, post, over(10), table)
    assert rlo.hand_way_refusal(ctx, post, over(25), table) is None
    # a LaterWay's path asks the lid's way first, then the hand's
    way = rlo.LaterWay(ctx, post, table, [0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(rlo, "lid_way_refusal", lambda *a_: None)
    assert way.path([a, b]) == why
    monkeypatch.setattr(rlo, "lid_way_refusal", lambda *a_: "the lid would sink")
    assert way.path([a, b]) == "the lid would sink"
    monkeypatch.setattr(approach, "body_check", lambda: None, raising=False)
    assert rlo.hand_way_refusal(ctx, post, [a, b], table) is None


def test_the_clock_is_asked_before_a_searchs_own_work_and_of_every_place_it_looks_at(ctx, monkeypatch):
    """spot_candidates' and wider_candidates' `stop` (the run's clock: SpotSearch.out_of_time). It was
    asked only before a reach check, of a place that had passed everything else: judging the room on the
    map, going through the table's places and passing over hundreds of them (off the table, set aside)
    went by without the clock — 1-3 s on a bare table, far more where little of it passes (the review of
    2026-11-19). It is asked before any of that work, and of every place looked at."""
    from box_opening.runtime import approach

    monkeypatch.setattr(approach, "_chain", lambda: _Chain())
    bare = _bare(monkeypatch, ctx)
    work = []
    for name in ("_spot_tiers", "_table_points"):
        real = getattr(rlo, name)
        monkeypatch.setattr(rlo, name, lambda *a, _real=real, _name=name, **k: work.append(_name) or _real(*a, **k))
    q, no = [0.0] * 7, lambda: True
    assert list(rlo.spot_candidates(ctx, bare, -0.07, q, reach=lambda *a: None, stop=no)) == []
    assert list(rlo.wider_candidates(ctx, bare, -0.07, q, reach=lambda *a: None, stop=no)) == []
    assert work == []
    # every place set aside, none a try: the clock is still asked of each, and ends it
    asked, reaches, passed = [], [], rlo.SpotsPassed()

    def stop():
        asked.append(1)
        return len(asked) > 20

    got = rlo.wider_candidates(
        ctx, bare, -0.07, q, reach=lambda *a: reaches.append(1), stop=stop, aside=lambda d: True, passed=passed
    )
    assert list(got) == [] and reaches == [] and len(asked) == 21
    assert 0 < passed.aside + passed.no_land <= 19  # (the first ask is before the work; of some 700 places)
    asked.clear()
    got = rlo.spot_candidates(ctx, bare, -0.07, q, reach=lambda *a: reaches.append(1), stop=stop, aside=lambda d: True)
    assert list(got) == [] and reaches == [] and len(asked) == 21


# --- the look again, over the lid the wrist sees (RAMMP 1.5, 2026-11-20) -------------------------------------
def _wrist_lid(dx=0.09, dy=-0.16, dz=-0.03):
    """The wrist's own find from the look pose: the lid `dx`, `dy` from where the look was aimed (the scene
    camera's place), its own table under it."""
    top = (BUTTON[0] + dx, BUTTON[1] + dy, BUTTON[2] + dz)
    table = top[2] - 0.093
    return SimpleNamespace(
        pose=ContainerPose(xyz=(top[0], top[1], table), yaw=0.0),
        top_xyz=top,
        table_points=_table(xy=top[:2], r=0.3, z=table),
        table_z_scene=table,
        table_extent=None,
        source="wrist",
        rough=False,
    )


LOOK_FRAMES = []  # each look's frame kept as its aim found no button (press_demo.dump_wrist_frame's tags)


def _lids(monkeypatch, *finds):
    """rp.lid_from_here scripted: each call's (fix, why) in turn; what it was asked with. The frame a look
    that found no button is kept as (press_demo.dump_wrist_frame) is counted in LOOK_FRAMES, not written."""
    from box_opening.tasks import press_demo

    asked, left = [], list(finds)
    LOOK_FRAMES.clear()
    monkeypatch.setattr(press_demo, "dump_wrist_frame", lambda watcher, tag: LOOK_FRAMES.append(tag))

    def lid_from_here(node, ctx_, runner_, watcher, args, locator, scene_fix, aimed_xy):
        asked.append((tuple(aimed_xy), getattr(scene_fix, "source", "scene"), locator is not None))
        fix, why = left.pop(0) if left else (None, "the wrist's frame from the look pose: no counter")
        return fix, why, None if fix is None else press_demo.BY_ONLY

    monkeypatch.setattr(rp, "lid_from_here", lid_from_here)
    return asked


def test_a_look_that_finds_no_button_looks_again_over_the_lid_the_wrist_sees(ctx, monkeypatch, tmp_path, capsys):
    """RAMMP 1.5, 2026-11-20 13:40-13:44: the scene camera's place 16-19 cm from the lid, the look short of it,
    the lid whole in the frame's corner, and four runs ended "no button from the look pose". The wrist's own
    finder has the lid in that frame: the look is planned again over it, flown, and the aim asked there; the run
    goes on with the wrist's lid as its box, on the wrist's own table, the scene camera asked nothing after."""
    lid = _wrist_lid()
    asked = _lids(monkeypatch, (lid, None))
    planned = []
    real = rp.plan_reach
    monkeypatch.setattr(
        rp,
        "plan_reach",
        lambda c, cfg, button, q, **k: (planned.append((c.cpose, tuple(button), k)), real(c, cfg, button, q, **k))[1],
    )
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [None, (BUTTON, 0.4), (UP, 9.0)])
    assert code == 0
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        "reach:look",
        "aim:reach-aim",
        *WAY_IN,
        "hold",
        *BACK,
        "aim:reach-after",
        *GRIP,
        *CLOSE,
        *CARRY,
        *HOME,
    ]
    assert asked == [(BUTTON[:2], "scene", True)] and LOOK_FRAMES == ["reach-look"]  # the first look's, kept
    # the look again: planned for the wrist's lid, with the box where the wrist has it and the press proven there
    first, again = planned[0], planned[1]
    assert first[1] == pytest.approx(BUTTON) and first[2] == {"depth": True, "looks": None, "shortest_walk": True}
    assert again[0] is lid.pose and again[1] == pytest.approx(lid.top_xyz) and again[2] == {"depth": True}
    assert ctx.worlds.table_top_z == pytest.approx(lid.table_z_scene)  # the wrist's own table from here on
    (row,) = (r for r in rows if r["leg"] == "look_again")
    assert (row["n"], row["planned"], row["had"], row["from_aimed_mm"]) == (1, True, "the scene camera", 184)
    assert row["lid_xyz"] == pytest.approx(list(lid.top_xyz), abs=1e-4)
    out = capsys.readouterr().out
    assert (
        "LOOK AGAIN 1 of 2: no button where the scene camera had the box; the wrist sees the lid at [0.750, -0.730, "
        "0.370], 184 mm from there — the look moves over it" in out
    )
    # the counter's edges read again on everything the run has seen of it, each camera named once
    assert "COUNTER (the scene camera and the wrist from a look pose)" in out
    assert "COUNTER (the scene camera, the wrist from a look pose and the wrist at the look)" in out
    assert "the wrist at the look and the wrist at the look" not in out
    assert "from the wrist's own find" in out and "from the scene camera's" not in out  # (the AIMED line's prior)
    assert out.rstrip().endswith("arm home")


def test_a_look_again_from_the_scene_cameras_place_measures_the_two_cameras_once(ctx, monkeypatch, tmp_path):
    """The look before was aimed where the scene camera had the box and the wrist has that lid elsewhere: one
    container by both cameras, handed to the check of the two (perception/camera_check.adopt) with the scene
    camera's fix and the wrist's, before the wrist's lid becomes the run's box. A second look again starts from
    the wrist's own place: no pair of the two cameras, nothing measured."""
    from box_opening.perception import camera_check

    a, b = _wrist_lid(), _wrist_lid(dx=0.16, dy=-0.10)
    _lids(monkeypatch, (a, None), (b, None))
    pairs = []

    def adopt(c, locator, scene_fix, wrist_fix, runner=None, by="", **told):
        pairs.append((getattr(scene_fix, "source", "scene"), wrist_fix, locator is not None, by))

    monkeypatch.setattr(camera_check, "adopt", adopt)
    code, _rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [None, None, None])
    assert code == 2 and [r["n"] for r in rows if r["leg"] == "look_again"] == [1, 2]
    ((source, wrist, had_locator, by),) = pairs
    assert source != "wrist" and wrist is a and had_locator and by


def test_two_looks_again_at_most_and_the_stop_says_so(ctx, monkeypatch, tmp_path, capsys):
    """A lid the wrist's finder has and the aim finds no button on is no container this run opens: after two
    looks again the STOP it was, the arm home, the looks counted in its words."""
    a, b = _wrist_lid(), _wrist_lid(dx=0.16, dy=-0.10)
    asked = _lids(monkeypatch, (a, None), (b, None), (_wrist_lid(dx=0.0, dy=-0.30), None))
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [None, None, None])
    assert code == 2
    assert rec.events == [
        "reach:look",
        "aim:reach-aim",
        "reach:look",
        "aim:reach-aim",
        "reach:look",
        "aim:reach-aim",
        "home",
    ]
    # each look again is asked from where the look before it was aimed, with the wrist's lid as the run's box
    assert asked == [(BUTTON[:2], "scene", True), (a.top_xyz[:2], "wrist", False)]
    assert [r["n"] for r in rows if r["leg"] == "look_again"] == [1, 2] and LOOK_FRAMES == ["reach-look"] * 3
    out = capsys.readouterr().out
    assert "LOOK AGAIN 2 of 2: no button where the wrist's own look had the box" in out
    assert (
        "STOP: no button from the look pose, nor from 2 looks again (no circle; each look again over the lid the "
        "wrist's frame showed; no look again: a reach looks again no more than 2 times) — nothing was pressed — "
        "returning home" in out
    )


def test_with_no_lid_in_the_wrists_frame_the_stop_is_as_it_was_and_says_why_no_look_again(
    ctx, monkeypatch, tmp_path, capsys
):
    asked = _lids(monkeypatch, (None, "the wrist's frame from the look pose: wrist camera: no counter in 1 frame"))
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [None])
    assert code == 2 and rec.events == ["reach:look", "aim:reach-aim", "home"] and len(asked) == 1
    assert not [r for r in rows if r["leg"] == "look_again"] and LOOK_FRAMES == ["reach-look"]
    assert (
        "STOP: no button from the look pose (no circle; no look again: the wrist's frame from the look pose: wrist "
        "camera: no counter in 1 frame) — nothing was pressed — returning home" in capsys.readouterr().out
    )


def test_a_lid_whose_look_does_not_plan_is_no_way_in_from_the_look_pose(ctx, monkeypatch, tmp_path, capsys):
    """The wrist sees the lid and no press plans for it from where the chair stands: the arm goes home, and that
    is what the run says (by hand: its STOP; guided: NO WAY IN, the chair is moved and the run looks again)."""
    real = rp.plan_reach
    for guided, want in ((False, 1), (True, rp.NO_WAY_IN)):
        _lids(monkeypatch, (_wrist_lid(), None))
        calls = []

        def plan_reach(c, cfg, button, q, _calls=calls, **k):
            _calls.append(tuple(button))
            return real(c, cfg, button, q, **k) if len(_calls) == 1 else (None, "30 deg: the look pose (IK_FAIL)")

        monkeypatch.setattr(rp, "plan_reach", plan_reach)
        real_flow = rp.run_reach_press

        def with_guide(node, ctx_, cfg, runner, watcher, args, fix, locator, _g=guided, _flow=real_flow):
            args.guide = _g
            return _flow(node, ctx_, cfg, runner, watcher, args, fix, locator)

        monkeypatch.setattr(rp, "run_reach_press", with_guide)
        code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path / str(guided), [None, (BUTTON, 0.4)])
        monkeypatch.setattr(rp, "run_reach_press", real_flow)
        assert code == want and rec.events == ["reach:look", "aim:reach-aim", "home"]
        (row,) = (r for r in rows if r["leg"] == "look_again")
        assert row["planned"] is False and row["why"] == "30 deg: the look pose (IK_FAIL)"
        out = capsys.readouterr().out
        word = "NO WAY IN" if guided else "STOP"
        assert (
            "%s: no reach-out press plans for the lid the wrist sees from the look pose, at [0.750, -0.730] (30 deg: "
            "the look pose (IK_FAIL)) — nothing was pressed — returning home" % word in out
        )
        assert ctx.no_way_in.startswith("no reach-out press plans for the lid the wrist sees")
        assert ctx.no_way_in_at == pytest.approx(_wrist_lid().top_xyz)  # the place the guidance is handed


def test_a_look_again_is_flown_only_where_the_runs_time_still_holds_it(ctx, monkeypatch, tmp_path, capsys):
    """The engine stops a run at its budget wherever it is. A look again and all a run does after its look need
    RELOOK_S + RELOOK_REST_S: with less left, none is flown, and the STOP says so."""
    import time

    asked = _lids(monkeypatch, (_wrist_lid(), None))
    short = rp.RELOOK_S + rp.RELOOK_REST_S - 5.0
    monkeypatch.setenv(rlo.RUN_BUDGET_ENV, json.dumps({"s": short, "from": round(time.monotonic(), 3), "go": False}))
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [None, (BUTTON, 0.4)])
    assert code == 2 and rec.events == ["reach:look", "aim:reach-aim", "home"] and asked == []
    assert "no look again: no time left for a look again (the run has " in capsys.readouterr().out
    # with the time for it, it is flown
    monkeypatch.setenv(rlo.RUN_BUDGET_ENV, json.dumps({"s": 90.0, "from": round(time.monotonic(), 3), "go": False}))
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path / "b", [None, (BUTTON, 0.4), (UP, 9.0)])
    assert code == 0 and rec.events[:4] == ["reach:look", "aim:reach-aim", "reach:look", "aim:reach-aim"]


def test_a_look_again_that_stops_part_way_ends_the_run_there(ctx, monkeypatch, tmp_path):
    _lids(monkeypatch, (_wrist_lid(), None))
    ends = {2: ("aborted", {"message": "stopped", "progress": 0.4})}  # the second goal sent: the look again
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [None, (BUTTON, 0.4)], ends=ends)
    assert code == 1 and rec.events == ["reach:look", "aim:reach-aim", "reach:look"]
    assert ctx.client.lets_go  # a compliant leg stopped part way is let go of there


def test_after_a_look_again_the_press_starts_from_the_higher_of_the_two_cameras_lid_tops(
    ctx, monkeypatch, tmp_path, capsys
):
    """Review of 2026-11-20: after a look again the "higher top" guard compared the wrist's top with the wrist's
    aim and the scene camera's top of the same lid was dropped (the wrist read the lid 39-58 mm under the scene
    camera's that day, and reads low on flatbot). The scene camera's top of the lid the look again took goes
    with it, and the press starts from the higher; the counter map after the aim is the last look's own, from
    the joints its frame was shot at."""
    lid = _wrist_lid()  # its top 30 mm under the scene camera's (BUTTON's z)
    _lids(monkeypatch, (lid, None))
    maps = []
    real = rlo.counter_map
    monkeypatch.setattr(
        rlo,
        "counter_map",
        lambda c, w, fix, q, tz, aim=False, more=(): maps.append((fix, list(q), aim, [f for f, _q in more]))
        or real(c, w, fix, q, tz, aim=aim, more=more),
    )
    low = (BUTTON[0], BUTTON[1], BUTTON[2] - 0.05)  # the aim's own height for the button, 50 mm under the scene's
    up = (low[0], low[1], low[2] + 0.009)  # ... and for the popped knob after the press, by the same camera
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [None, (low, 0.4), (up, 9.0)])
    assert code == 0 and ctx.scene_top_z == pytest.approx(BUTTON[2])
    out = capsys.readouterr().out
    assert "the scene camera puts the lid 50 mm higher than the wrist's aim: pressing from that height" in out
    assert "the wrist's own find puts the lid" not in out
    # the three maps: the first look's (the scene camera's fix), the look again's, and the aim's after it
    assert [(m[2], len(m[3])) for m in maps] == [(False, 0), (False, 1), (True, 1)]
    assert maps[1][0] is lid and maps[2][0] is lid and maps[1][1] == maps[2][1] != maps[0][1]  # shot from the look pose
    assert maps[1][3][0].top_xyz == pytest.approx(BUTTON)  # ... pooled with the scene camera's


def test_a_wrist_fix_presses_from_the_scene_cameras_top_only_where_main_handed_it_one(
    ctx, monkeypatch, tmp_path, capsys
):
    """The run's own fix the wrist's (its look from rest): with the scene camera's top of the same lid
    (ctx.scene_top_z: main, after the wrist's look) the press starts from the higher of the three; without one,
    from the higher of the wrist's find and its aim, as before, and said as what it is."""
    real = rp.run_reach_press
    low = (BUTTON[0], BUTTON[1], BUTTON[2] - 0.05)
    up = (low[0], low[1], low[2] + 0.009)  # the popped knob after the press, as the same camera reads it
    for find_dz, scene_top, said in (
        # the wrist's find 30 mm under the scene camera's top of the same lid: the scene camera's is the higher
        (-0.03, BUTTON[2], "the scene camera puts the lid 50 mm higher than the wrist's aim"),
        (0.0, None, "the wrist's own find puts the lid 50 mm higher than the wrist's aim"),
        (0.0, BUTTON[2] - 0.10, "the wrist's own find puts the lid 50 mm higher than the wrist's aim"),
    ):

        def by_the_wrist(node, ctx_, cfg, runner, watcher, args, fix, locator, _dz=find_dz, _top=scene_top, _real=real):
            fix.source, ctx_.scene_top_z = "wrist", _top
            fix.top_xyz = (BUTTON[0], BUTTON[1], BUTTON[2] + _dz)
            return _real(node, ctx_, cfg, runner, watcher, args, fix, None)

        monkeypatch.setattr(rp, "run_reach_press", by_the_wrist)
        where = tmp_path / ("%s-%s" % (find_dz, scene_top))
        code, _rec, _chain, _rows = _full_flow(ctx, monkeypatch, where, [(low, 0.4), (up, 9.0)])
        monkeypatch.setattr(rp, "run_reach_press", real)
        out = capsys.readouterr().out
        assert code == 0 and said + ": pressing from that height" in out, (scene_top, out[-1500:])
        assert "from the wrist's own find" in out  # the AIMED line names the prior it measured from
    # a scene fix flown and aimed, as ever: its own top, said as the scene camera's
    code, _rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path / "scene", [(low, 0.4), (up, 9.0)])
    out = capsys.readouterr().out
    assert code == 0 and "the scene camera puts the lid 50 mm higher than the wrist's aim" in out
    assert "0 mm from the scene camera's" in out and "from the wrist's own find" not in out


# the lid under the look by the look's own frame (reach_press.lid_under_look), 30 mm under the scene camera's
# top (BUTTON's z) and on its own counter, and what the look's aims are then asked with besides its top
LOOK_TOP, LOOK_COUNTER = BUTTON[2] - 0.03, BUTTON[2] - 0.03 - 0.093
BY_LOOK = {"lid_by_view": True}


def _lid_under_look(monkeypatch):
    trp._look_frame(monkeypatch, tops=[(BUTTON[0] + 0.004, BUTTON[1] - 0.002, LOOK_TOP, LOOK_COUNTER)])


def test_a_lid_the_looks_frame_measures_lower_than_the_scene_cameras_is_pressed_from_the_scene_cameras_top(
    ctx, monkeypatch, tmp_path, capsys
):
    """The look's aim goes by the lid its own frame measured, 30 mm under the scene camera's top; the press
    still starts from the highest of the tops it always went by, the scene camera's here, as it did before."""
    _lid_under_look(monkeypatch)
    low = (BUTTON[0], BUTTON[1], LOOK_TOP)  # the aim's own height for the button, the look frame's lid
    up = (low[0], low[1], low[2] + 0.009)  # ... and for the popped knob after the press, by the same camera
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(low, 0.4), (up, 9.0)])
    assert code == 0 and rec.aims[0] == ("reach-aim", LOOK_TOP, BUTTON[:2], BY_LOOK)
    out = capsys.readouterr().out
    assert "the scene camera puts the lid 30 mm higher than the wrist's aim: pressing from that height" in out
    assert "LOOK: the look pose's own frame has the lid 4 mm from the aimed point" in out


def test_an_open_box_under_a_lid_the_looks_frame_measures_has_its_lid_taken_off_unpressed(
    ctx, monkeypatch, tmp_path, capsys
):
    _lid_under_look(monkeypatch)
    code, rec, _chain, rows = _full_flow(ctx, monkeypatch, tmp_path, [(UP, 9.0)])
    assert code == 0
    assert rec.events == ["reach:look", "aim:reach-aim", *GRIP, *CLOSE, *CARRY, *HOME]
    assert rec.aims[0] == ("reach-aim", LOOK_TOP, BUTTON[:2], BY_LOOK)
    assert [(r["button_above_lid_mm"], r["opened"]) for r in rows if r["leg"] == "open_box"] == [(9.0, True)]
    assert "ALREADY OPEN" in capsys.readouterr().out


def test_a_knob_in_between_under_a_lid_the_looks_frame_measures_is_rechecked_by_that_lid(ctx, monkeypatch, tmp_path):
    _lid_under_look(monkeypatch)
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, [(BUTTON, 4.4), (BUTTON, 1.0), (UP, 9.0)])
    assert code == 0
    assert [a for a in rec.aims if a[0] != "reach-after"] == [
        ("reach-aim", LOOK_TOP, BUTTON[:2], BY_LOOK),
        ("reach-recheck", LOOK_TOP, BUTTON[:2], BY_LOOK),
    ]


def _prior_button(fix):
    """The look's prior button over the lid `fix`, as look_again makes it."""
    from box_opening.models.container import from_container

    b = from_container(fix.pose, ContainerModel.load(PINK).button_offset)
    return float(b[0]), float(b[1]), float(fix.top_xyz[2])


def test_after_a_look_again_the_aims_go_by_the_look_agains_lid_not_the_first_looks_frame(ctx, monkeypatch, tmp_path):
    """The lid the first look's frame measured is the one under THAT look: a look again stands over another
    lid, and its aims, the recheck too, go by that lid's top as they did before."""
    _lid_under_look(monkeypatch)
    lid = _wrist_lid()
    _lids(monkeypatch, (lid, None))
    aims = [None, (BUTTON, 4.4), (BUTTON, 1.0), (UP, 9.0)]
    code, rec, _chain, _rows = _full_flow(ctx, monkeypatch, tmp_path, aims)
    assert code == 0
    again = _prior_button(lid)
    assert [a for a in rec.aims if a[0] != "reach-after"] == [
        ("reach-aim", LOOK_TOP, BUTTON[:2], BY_LOOK),
        ("reach-aim", again[2], again[:2], {}),
        ("reach-recheck", again[2], again[:2], {}),
    ]


# ---- 2026-12-04: liberal spots, the microwave's top ---------------------------------------------------------


def test_a_spot_right_beside_the_box_is_taken_over_the_counters_depth_holes(ctx, monkeypatch):
    """Owner 2026-12-04: "we need to be very liberal with where we can place the lid. it can be placed right next
    to, behind, or to the side of the box, as long as the arm doesn't collide with anything." Runs
    20261204-212019 and -212440 ended before the press with every spot near the box "on N cm2 the cameras did not
    see": the white glossy counter's depth holes. A hole beside the box (on its left, seen from the arm) refuses
    nothing now (clear_table.UNSEEN_REFUSES off): the first spot offered is the nearest the box on that side, over
    the hole, outside the 20 mm no-land ring, with room for the hand from the box. Where unseen cells refuse, as
    before, no spot over the hole is offered."""
    from box_opening.perception import clear_table as ct
    from box_opening.runtime import approach

    monkeypatch.setattr(approach, "_chain", lambda: _Chain())
    ctx.model = ContainerModel.load(PINK)
    bx, by = float(ctx.cpose.xyz[0]), float(ctx.cpose.xyz[1])
    n, cell = 70, 0.02
    x0, y0 = bx - n * cell / 2, by - n * cell / 2
    X, Y = np.meshgrid(x0 + (np.arange(n) + 0.5) * cell, y0 + (np.arange(n) + 0.5) * cell, indexing="ij")
    tall = np.where(np.hypot(X - bx, Y - by) <= 0.0525, 0.121, np.nan)  # the box
    hole = np.hypot(X - bx, Y - (by + 0.20)) < 0.08  # beside it, on its left: no depth
    tmap = ct.TableMap(x0, y0, cell, tall, ~hole, np.zeros((n, n), bool), (bx, by))

    def first():
        return next(rlo.spot_candidates(ctx, tmap, -0.07, [0.0] * 7, reach=lambda *a: None))

    drop, tier, _says = first()
    lid_r = 0.5 * max(ctx.model.lid_dims[:2])
    under = np.hypot(X - drop.xyz[0], Y - drop.xyz[1]) < lid_r
    assert tier == "clear" and rlo.SIDES[rlo.spot_side(ctx.cpose, drop.xyz)] == "beside the box"
    assert (under & hole).sum() >= 3  # over the hole
    assert 0.0 < rlo.box_clearance(ctx, drop) and math.hypot(drop.xyz[0] - bx, drop.xyz[1] - by) < 0.25
    monkeypatch.setattr(ct, "UNSEEN_REFUSES", True)  # as before 2026-12-04: no spot over the hole
    drop, _tier, _says = first()
    assert not (np.hypot(X - drop.xyz[0], Y - drop.xyz[1]) < lid_r + 0.015)[hole].any()


def _microwave_seen(front_x=0.60, y0=-1.20, y1=-0.90, rise=0.26, table_z=TABLE_Z):
    """A MicrowaveSeen as the scene fix keeps it: a microwave whose front stands at `front_x` from y `y0` to `y1`,
    its top `rise` over the counter, outlined (its mask's columns) by a scene camera 0.21 m over the counter in
    front of it, looking along +x (the demo kitchen's, under the top)."""
    from box_opening.perception.scene_source import MicrowaveSeen

    cam = np.array([0.20, 0.5 * (y0 + y1), table_z + 0.21])
    R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # columns: image right, down, forward
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, cam
    k = np.array([[300.0, 0.0, 320.0], [0.0, 300.0, 200.0], [0.0, 0.0, 1.0]])

    def pixel(p):
        c = R.T @ (np.asarray(p, float) - cam)
        return k[0, 0] * c[0] / c[2] + k[0, 2], k[1, 1] * c[1] / c[2] + k[1, 2]

    cols = []
    for y in np.linspace(y1, y0, 40):
        u, vb = pixel((front_x, y, table_z))
        _u, vt = pixel((front_x, y, table_z + rise))
        cols.append((u, vt, vb))
    return MicrowaveSeen(np.array(cols), k, T, np.zeros((0, 3), np.float32), True, 0.9, (0.0, 0.0, 640.0, 400.0))


def test_where_the_counter_has_no_spot_the_lid_goes_on_top_of_the_microwave(ctx, monkeypatch, tmp_path, capsys):
    """Owner 2026-12-04: "if it fails to find a spot for the lid, we need to just make it set the lid on top of
    the microwave. the microwave will ALWAYS be to the right of the box and will always be open. the scene camera
    will always see it too." No spot on the counter has a carry that plans (here: none offered at all): the top of
    the microwave the scene segmenter boxed, found from its outline over the counter the camera measured
    (clear_table.microwave_top), is the lid's spot, chosen before the press; the carry goes there, and the set-down
    goes by the top's height as a counter spot's goes by the table (chosen_spot: the top as far over the table the
    set-down goes by as the cameras put it)."""
    monkeypatch.setattr(rlo, "spot_candidates", lambda *a, **k: iter(()))
    monkeypatch.setattr(rlo, "wider_candidates", lambda *a, **k: iter(()))
    code, rec, _chain, rows = _full_flow(
        ctx,
        monkeypatch,
        tmp_path,
        [(BUTTON, 0.4), (UP, 9.0)],
        extent=ROOMY,
        scene=_table(),
        spot_before=True,
        microwave=_microwave_seen(),
    )
    out = capsys.readouterr().out
    assert code == 0, out[-2000:]
    (before,) = (r for r in rows if r["leg"] == "lid_spot_before")
    (spot,) = (r for r in rows if r["leg"] == "lid_spot")
    top_z = TABLE_Z + 0.26
    assert before["why"] is None and before["tier"] == "the microwave"
    assert before["xyz"][2] == pytest.approx(top_z, abs=0.005) and spot["xyz"] == pytest.approx(before["xyz"], abs=1e-3)
    x, y = before["xyz"][:2]
    lid_r = 0.5 * max(ctx.model.lid_dims[:2])
    assert x >= 0.60 + lid_r + 0.04 - 0.005 and -1.20 + lid_r < y < -0.90 - lid_r  # on its top, behind its front
    assert (
        "LID SPOT: none on the counter — on top of the microwave at [%.2f, %.2f], its top at %.3f"
        % (
            x,
            y,
            before["xyz"][2],
        )
        in out
    )
    _kind, hover, _quat = rec.legs["lid:carry"].target
    assert hover[2] > top_z + ctx.model.lid_dims[2]  # the carry comes over the top, not into it
    assert [r for r in rows if r["leg"] == "spot_map"]  # the map it judged, kept for a replay


def test_with_no_microwave_seen_and_no_spot_on_the_counter_the_run_ends_before_the_press(
    ctx, monkeypatch, tmp_path, capsys
):
    """The fallback's own end: no spot on the counter and no microwave boxed by the scene segmenter — the run ends
    before the arm reaches out (no_spot), nothing pressed, the line saying why for both."""
    from box_opening import node

    monkeypatch.setattr(rlo, "spot_candidates", lambda *a, **k: iter(()))
    monkeypatch.setattr(rlo, "wider_candidates", lambda *a, **k: iter(()))
    sent = len(ctx.client.executed)
    code, rec, _chain, rows = _full_flow(
        ctx, monkeypatch, tmp_path, [(BUTTON, 0.4), (UP, 9.0)], extent=ROOMY, scene=_table(), spot_before=True
    )
    assert code == 1 and rec.events == [] and len(ctx.client.executed) == sent and ctx.lid_spot is None
    (before,) = (r for r in rows if r["leg"] == "lid_spot_before")
    assert before["xyz"] is None and before["why"].endswith(
        "on top of the microwave: the scene segmenter boxed no microwave"
    )
    out = capsys.readouterr().out
    assert "STOP: no spot for the lid on the table the scene camera measured (" in out
    assert "on top of the microwave: the scene segmenter boxed no microwave" in out
    err = node.error_for("open_box", code, out.splitlines())
    assert (err.error_code, err.recoverable) == ("no_spot", True)


# ---- 2026-12-07: the least turn on the carry (item 20) ---------------------------------------------------------


def test_the_least_turn_keeps_the_wrist_camera_within_the_cone_of_the_box_nearest_the_hands_own_heading(ctx):
    """THE LEAST TURN ON THE CARRY: the set-down's yaw that heads the wrist camera nearest the hand's own heading at
    the grip within CARRY_TURN_CONE_DEG of the box's centre — the grip's own where it is inside that cone (no turn),
    else the cone's edge on the grip's side; the cone the camera's body's own half-angle (atan 50/85)."""
    from box_opening.tasks import press_demo as pd

    assert rlo.CARRY_TURN_LEAST and rlo.CARRY_TURN_CONE_DEG == pytest.approx(math.degrees(math.atan2(0.05, 0.085)))
    ctx.model = ContainerModel.load(PINK)
    box = (0.62, -0.08)
    ctx.cpose = ContainerPose(xyz=(*box, 0.16), yaw=0.0)
    cone = math.radians(rlo.CARRY_TURN_CONE_DEG)
    for spot in [(0.63, -0.30), (0.85, -0.10), (0.45, -0.12), (0.62, 0.15)]:
        d = rlo.toward_bowl(ctx, ContainerPose(xyz=(*spot, 0.16), yaw=0.0))
        toward = math.atan2(box[1] - spot[1], box[0] - spot[0])
        for off_deg in (-170.0, -90.0, -31.0, -10.0, 0.0, 25.0, 60.0, 179.0):
            grip = toward + math.radians(off_deg)
            yaw, full = rlo.least_turn_yaw(ctx, grip, d)
            assert full == pytest.approx(d.yaw)  # the full turn: toward_bowl's
            got = rlo.camera_heading(pd.place_quat(ctx.model, ContainerPose(xyz=d.xyz, yaw=yaw)))
            off = math.remainder(got - toward, 2 * math.pi)
            assert abs(off) <= cone + 1e-9
            if abs(math.radians(off_deg)) <= cone:
                assert math.remainder(got - grip, 2 * math.pi) == pytest.approx(0.0, abs=1e-9)  # no turn at all
            else:  # the cone's edge on the grip's side: the least turn there
                assert off == pytest.approx(math.copysign(cone, math.remainder(math.radians(off_deg), 2 * math.pi)))


def _flatbot_spot_beside(ctx, monkeypatch, tmp_path):
    """The on-flatbot test's setup (..._turns_toward_the_box_on_the_carry): flatbot's kinematics and body model, a
    spot beside the box from where the lift before the press ends. Returns a namespace of it."""
    from box_opening.runtime.kinematics import mat_to_quat_xyzw

    chain, cfg, home = trp._on_flatbot(ctx, monkeypatch)
    _body_on(chain, tmp_path, monkeypatch)
    box = FLATBOT_BOXES[1]
    button = (box[0], box[1], LID)
    table_z = LID - 0.10
    ctx.cpose = rp.cpose_for_button(button, 0.0, ctx.model.button_offset)
    ctx.worlds.table_top_z = table_z
    plan, why = rp.plan_reach(ctx, cfg, button, home, depth=True)
    assert why is None
    way, why, _kind = rp.solve_way_in(ctx, cfg, button, plan.tilt_deg, plan.look_leg.goal_joints)
    assert way is not None, why

    def heading(q):
        return rlo.camera_heading(mat_to_quat_xyzw(np.asarray(chain.fk([float(v) for v in q])[0], float)))

    monkeypatch.setattr(rp, "_plan_motion", _plan_by_ik(chain, home))
    plain, q_grip, why = rlo.lift_before_press(ctx, cfg, way.stroke, LID)
    assert plain is not None, why
    q_end = [float(v) for v in plain.legs[-1].goal_joints]
    _bare(monkeypatch, ctx)
    tmap = _standing_ring(box, 0.45, 0.55)
    drop, tier, says = next(rlo.spot_candidates(ctx, tmap, table_z, q_end, seeds=(home,)))
    toward = math.atan2(box[1] - drop.xyz[1], box[0] - drop.xyz[0])
    stroke = rlo.camera_heading(way.stroke.quat)
    later = rlo.LaterWay.over(ctx, tmap, table_z, table_z, q_end, q_grip=q_grip)
    return SimpleNamespace(
        chain=chain, cfg=cfg, home=home, way=way, plain=plain, q_grip=q_grip, q_end=q_end, tmap=tmap,
        table_z=table_z, drop=drop, tier=tier, says=says, toward=toward, stroke=stroke, heading=heading, later=later,
    )  # fmt: skip


def test_on_flatbot_the_carry_turns_the_hand_the_least_that_keeps_its_wrist_camera_toward_the_box(
    ctx, monkeypatch, tmp_path
):
    """Owner 2026-12-07 (item 20; 2026-10-29 12:02: a 91 deg turn, 6.0 s of a 7.8 s carry). Flatbot, the spot beside
    the box the full-turn test sets down at: the carry from the grip sets the lid down with the wrist camera at the
    heading nearest the grip's within the cone of the box (the cone's edge on the grip's side), every pose of its way
    down so turned, its path asked of the turning hand where it really is; the turn on it much less than the full
    one; Carry.turn says so, and the spot before the press keeps it (its turn, its row)."""
    s = _flatbot_spot_beside(ctx, monkeypatch, tmp_path)
    full = math.remainder(s.toward - s.stroke, 2 * math.pi)
    assert abs(math.degrees(full)) > 40.0  # a turn the cone saves something of
    carry, why = rlo.plan_carry(ctx, s.cfg, s.q_end, s.drop, way=s.later, first=True)
    assert carry is not None, why
    cone = math.radians(rlo.CARRY_TURN_CONE_DEG)
    edge = s.toward - math.copysign(cone, full)  # the cone's edge nearest the grip's heading
    for lg in carry.legs:
        assert math.remainder(s.heading(lg.goal_joints) - edge, 2 * math.pi) == pytest.approx(0.0, abs=5e-3)
    turn = carry.turn
    assert turn["least"] is True and turn["why"] is None and turn["cone_deg"] == pytest.approx(30.5, abs=0.1)
    assert turn["full_deg"] == pytest.approx(math.degrees(full), abs=0.5)
    assert turn["turn_deg"] == pytest.approx(math.degrees(full) - math.copysign(rlo.CARRY_TURN_CONE_DEG, full), abs=0.5)
    assert carry.drop.yaw != pytest.approx(s.drop.yaw)  # the spot as set down: the least turn's yaw
    # before the press: that turn, kept with the carry for after it
    got, kept, after, why = rlo._carry_before_press(
        ctx, s.cfg, s.way.stroke, s.drop, s.tmap, s.table_z, (s.plain, s.q_grip)
    )
    assert why is None and kept is not None and kept.turn["least"]
    assert math.degrees(got) == pytest.approx(turn["turn_deg"], abs=0.5)


@pytest.mark.parametrize("refuse", ["room", "unseen", "reach", "planner", "path"])
def test_on_flatbot_where_the_least_turn_is_refused_the_carry_turns_all_the_way_as_before(
    ctx, monkeypatch, tmp_path, refuse
):
    """Each of the least turn's checks refusing it, the full turn, planned as before (the camera heading at the box's
    centre at the set-down), Carry.turn saying why not the least: the room at the spot turned the least
    (clear_table.clearance), the camera over cells the cameras did not see (camera_unseen), the hand's reach
    there (drop_reachable), the planner refusing its carry, and the checks along the flown path (LaterWay.path,
    the hand turning less ending nearer what stands)."""
    from box_opening.perception import clear_table

    s = _flatbot_spot_beside(ctx, monkeypatch, tmp_path)
    full_yaw = s.drop.yaw

    def lesser(yaw):
        return abs(math.remainder(float(yaw) - float(full_yaw), 2 * math.pi)) > 1e-3

    if refuse == "room":
        real = clear_table.clearance

        def clearance(tmap, xy, quat, lid_r, tips_h, near_m=0.25):
            got = real(tmap, xy, quat, lid_r, tips_h, near_m)
            # the hand turned other than all the way: 5 mm nearer what stands than the wrist camera may come
            off = abs(math.remainder(rlo.camera_heading(quat) - s.toward, 2 * math.pi)) > 1e-3
            return (-0.005, "the wrist camera") if off else got

        monkeypatch.setattr(clear_table, "clearance", clearance)
        said = "nearer what stands"
    elif refuse == "unseen":
        monkeypatch.setattr(rlo, "camera_unseen", lambda tmap, xy, quat: 4)
        said = "the cameras did not see"
    elif refuse == "reach":
        reach = rlo.drop_reachable
        monkeypatch.setattr(
            rlo,
            "drop_reachable",
            lambda ctx_, d, q, *a, **k: "no straight-down hand reaches it"
            if lesser(d.yaw)
            else reach(ctx_, d, q, *a, **k),
        )
        said = "no straight-down hand reaches it"
    elif refuse == "planner":
        plan = rp._plan_motion

        def plan_motion(ctx_, state, name, target, world, speed):
            if name == "lid:carry" and target[0] == "pose":
                off = abs(math.remainder(rlo.camera_heading(target[2]) - s.toward, 2 * math.pi)) > 1e-3
                if off:
                    raise RuntimeError("planning failed for lid:carry: MotionGenStatus.IK_FAIL")
            return plan(ctx_, state, name, target, world, speed)

        monkeypatch.setattr(rp, "_plan_motion", plan_motion)
        said = "IK_FAIL"
    else:
        real_path = s.later.path

        def path(pts):
            off = abs(math.remainder(s.heading(pts[-1]) - s.toward, 2 * math.pi)) > 5e-3
            return "the wrist camera would pass 3 mm inside what it must keep" if off else real_path(pts)

        s.later.path = path
        said = "the wrist camera would pass 3 mm inside"
    carry, why = rlo.plan_carry(ctx, s.cfg, s.q_end, s.drop, way=s.later, first=True)
    assert carry is not None, why
    for lg in carry.legs:  # the full turn, as before: the camera heading at the box's centre
        assert math.remainder(s.heading(lg.goal_joints) - s.toward, 2 * math.pi) == pytest.approx(0.0, abs=5e-3)
    assert carry.turn["least"] is False and said in carry.turn["why"]
    assert carry.turn["turn_deg"] == carry.turn["full_deg"] and carry.drop.yaw == pytest.approx(full_yaw)


def test_with_the_least_turn_off_or_from_one_spot_to_the_next_the_carry_turns_all_the_way(ctx, monkeypatch, tmp_path):
    """CARRY_TURN_LEAST off: the full turn, Carry.turn saying it is off; a carry from where a set-down left the lid
    (`held`: one spot to the next) is not asked it at all (Carry.turn None), as before."""
    s = _flatbot_spot_beside(ctx, monkeypatch, tmp_path)
    monkeypatch.setattr(rlo, "CARRY_TURN_LEAST", False)
    carry, why = rlo.plan_carry(ctx, s.cfg, s.q_end, s.drop, way=s.later, first=True)
    assert carry is not None, why
    assert math.remainder(s.heading(carry.legs[0].goal_joints) - s.toward, 2 * math.pi) == pytest.approx(0.0, abs=5e-3)
    assert carry.turn is None
    monkeypatch.setattr(rlo, "CARRY_TURN_LEAST", True)
    asked = []
    monkeypatch.setattr(rlo, "lesser_turn", lambda *a: asked.append(a) or (None, {}))
    rlo.plan_carry(ctx, s.cfg, s.q_end, s.drop, held=s.q_end, over_box=True, way=s.later)
    assert asked == []


def test_the_carry_planned_before_the_press_keeps_its_least_turn_and_is_planned_again_where_the_box_moved_off_it(
    ctx, monkeypatch, tmp_path
):
    """reuse_carry of a carry planned before the press with the least turn: flown as planned, its spot's yaw the
    least turn's and its Carry.turn kept; where the box now stands so that the camera at that set-down is outside
    the cone of it, not flown (planned again: CarrySearch), said why."""
    s = _flatbot_spot_beside(ctx, monkeypatch, tmp_path)
    planned, why = rlo.plan_carry(ctx, s.cfg, s.q_end, s.drop, way=s.later, first=True)
    assert planned is not None and planned.turn["least"], why
    got, off, why = rlo.reuse_carry(ctx, s.cfg, planned, s.q_end, s.drop, s.later, q_grip=s.q_grip)
    assert got is not None, why
    assert got.drop.yaw == pytest.approx(planned.drop.yaw) and got.turn == planned.turn and got.quat == planned.quat
    # the box 8 cm round it: the planned camera heading now 40 deg and more off the box's centre
    bx, by = float(ctx.cpose.xyz[0]), float(ctx.cpose.xyz[1])
    dx, dy = bx - s.drop.xyz[0], by - s.drop.xyz[1]
    side = math.copysign(1.0, planned.turn["turn_deg"] - planned.turn["full_deg"])
    ctx.cpose = ContainerPose(xyz=(bx + side * 0.4 * dy, by - side * 0.4 * dx, ctx.cpose.xyz[2]), yaw=ctx.cpose.yaw)
    off_box = abs(math.remainder(rlo.camera_heading(planned.quat) - rlo.bowl_heading(ctx, s.drop.xyz[:2]), 2 * math.pi))
    assert math.degrees(off_box) > rlo.CARRY_TURN_CONE_DEG + 0.5
    got, off, why = rlo.reuse_carry(ctx, s.cfg, planned, s.q_end, s.drop, s.later, q_grip=s.q_grip)
    assert got is None and "off the box as it stands now" in why


def test_on_run_1s_map_the_least_turn_is_asked_at_every_spot_and_says_what_it_saves(monkeypatch, capsys):
    """Replay, 2026-11-17 16:40's map and the joints its carry began at (flatbot's bare arm: no chair or user, no
    counter keep-out): for each spot the tiers offer, the full turn and the least, and whether the least passes the
    checks at the spot (lesser_turn: the table under the lid and the hand, the room, the camera over cells the
    cameras saw, the reach). Printed for the report; every least turn within the cone."""
    from box_opening.runtime import approach
    from box_opening.runtime.kinematics import ArmChain

    chain = ArmChain(root="arm_mount", path=flatbot_urdf())
    ctx, tmap = _run1(monkeypatch, chain)
    monkeypatch.setattr(approach, "body_check", lambda: None, raising=False)
    # the spots as the tiers offer them (their reach not asked here: lesser_turn asks the least turn's own)
    offered = list(
        rlo.spot_candidates(
            ctx, tmap, flown.RUN1_TABLE_Z, flown.RUN1_Q_CLEAR, reach=lambda *a: None, passed=rlo.SpotsPassed()
        )
    )
    assert offered
    lines = []
    for d, tier, _says in offered[:8]:
        if rlo._spot_lean(d):
            continue
        got, said = rlo.lesser_turn(ctx, flown.RUN1_Q_CLEAR, d, tmap)
        lines.append(
            "[%.2f, %.2f] %s: full %+.0f deg, least %s"
            % (d.xyz[0], d.xyz[1], tier, said["full_deg"], "%+.0f" % said["turn_deg"] if got else said["why"])
        )
        if got is not None:
            assert abs(said["turn_deg"]) <= abs(said["full_deg"]) + 1e-6
    with capsys.disabled():
        sys.stdout.write("\nrun 1's map, the least turn at each spot offered:\n  %s\n" % "\n  ".join(lines))


# ---- 2026-12-07: the grip in one move (item 26) ----------------------------------------------------------------


class _ScaledPadsArm(_PadsArm):
    """_PadsArm with its joints K times the pads' metres (a 2 mm step K x 2 mrad: about a real arm's joint arc per
    millimetre at the tool; the re-timer's v_floor is in rad/s)."""

    K = 3.0

    def fk(self, q):
        return np.eye(3), np.asarray([float(v) / self.K for v in q[:3]], float) - np.asarray(
            dp.DOWN_CONTACT_TOOL, float
        )

    def straight_line(self, q0, xyz, quat, max_step_rad=None):
        a = np.asarray([float(v) for v in q0], float)
        b = a.copy()
        b[:3] = self.K * (np.asarray(xyz, float) + np.asarray(dp.DOWN_CONTACT_TOOL, float))
        n = max(1, int(math.ceil(float(np.abs(b - a).max()) / (0.002 * self.K))))
        return [list(a + (b - a) * (k / n)) for k in range(n + 1)], None


def _one_move_rig(ctx, monkeypatch, tmp_path, opens_after=None, plans_left=False, first_poll=0.0, lid_at=None):
    """_grip_from_hold on _ScaledPadsArm (its first three joints the closed pads, K x), the hold's pads at z 0.40 on
    the stroke's line, a spot chosen before the press, the real Runner; the client polls the execution's stop_when
    at 400 points of its time from `first_poll` on (none before: what the execution hosts runs first),
    keeping each as feedback, the arm measured on the reference — held at `lid_at` (pads z) where it would come lower
    (the open fingertips on the lid). The knuckle reads open `opens_after` polls after the open went out (None:
    never), shut before. The lookahead's CarrySearch has carry and home `plans_left` to plan, or none; the close and
    what follows it, and the way back to the look pose, are stand-ins.
    Returns (code, the rig: what they got and its record, rows)."""
    from collections import deque

    from box_opening.runtime import approach
    from box_opening.runtime.runner import Runner
    from box_opening.runtime.stamps import secs

    arm = _ScaledPadsArm()
    K = arm.K
    monkeypatch.setattr(approach, "_chain", lambda: arm)
    monkeypatch.setattr(dp, "line_refusal", lambda chain, pts: None)
    ctx.model = ContainerModel.load(PINK)
    ctx.client.compliant = True
    ctx.lid_spot = object()  # chosen before the press
    cfg = load_press_demo(PINK)
    tool = np.asarray(dp.DOWN_CONTACT_TOOL, float)
    held = [K * 0.6, K * -0.2, K * 0.40, 0.0, 0.0, 0.0, 0.0]
    way = SimpleNamespace(
        stroke=SimpleNamespace(q0=[K * 0.6, K * -0.2, K * 0.45, 0.0, 0.0, 0.0, 0.0], quat=list(trp.DOWN_QUAT)),
        plan=SimpleNamespace(tilt_deg=0.0),
    )
    seen = {"touch_xyz": [0.6, -0.2, 0.40], "held_joints": list(held)}
    open_cmd = rlo.grip_open_cmd(ctx.model)
    rig = SimpleNamespace(polls=0, open_at=None, holds=[], got={}, back=[], finished=0, executions=[])
    sent = ctx.client.gripper_send

    def gripper_send(position):
        if rig.open_at is None and float(position) == pytest.approx(open_cmd):
            rig.open_at = rig.polls
        return sent(position)

    def knuckle_after(after, timeout_s):
        is_open = opens_after is not None and rig.open_at is not None and rig.polls - rig.open_at >= opens_after
        return (open_cmd if is_open else AIR), float(rig.polls)

    def execute(traj_, speed, guard=None, while_running=None, stop_when=None, gains=None):
        ctx.client.executed.append((len(traj_.points), speed))
        ctx.client.exec_starts.append(list(traj_.points[0].positions))
        T = secs(traj_.points[-1].time_from_start)
        t = np.array([secs(p.time_from_start) for p in traj_.points])
        Q = np.array([list(p.positions) for p in traj_.points])
        info = {"message": "", "progress": 0.0, "sent_at": 0.0, "sent_traj": traj_, "feedback_q": deque()}
        ctx.client.last_execution = info
        rig.executions.append(info)
        if while_running is not None:
            info["while_running"] = while_running()
        for k in range(401):
            f = k / 400.0
            if f < first_poll:
                continue
            q = np.array([np.interp(f * T, t, Q[:, j]) for j in range(Q.shape[1])])
            if lid_at is not None and q[2] < K * lid_at:
                q[2] = K * lid_at  # the pads stand on the lid
            info["feedback_q"].append((f * T, f, list(q), None))
            info["progress"] = f
            ctx.client.live = list(q)
            rig.polls += 1
            if stop_when is not None and stop_when(f):
                info["message"] = "stopped part-way: what it was watching for happened"
                return "stopped", info
        ctx.client.live = list(Q[-1]) if lid_at is None else [*Q[-1][:2], max(Q[-1][2], K * lid_at), *Q[-1][3:]]
        info["progress"] = 1.0
        return "arrived", info

    monkeypatch.setattr(ctx.client, "gripper_send", gripper_send)
    monkeypatch.setattr(ctx.client, "knuckle_after", knuckle_after)
    monkeypatch.setattr(ctx.client, "execute", execute)
    monkeypatch.setattr(ctx.client, "hold", lambda q: rig.holds.append(list(q)) or True, raising=False)
    ctx.client.live = list(held)

    def finish():
        rig.finished += 1
        return "AHEAD"

    search = SimpleNamespace(plans_left=lambda: plans_left, finish=finish)
    monkeypatch.setattr(rlo, "grip_ahead_rise", lambda *a, **k: ("LIFT", None, search))

    def close_and_carry(ctx_, cfg_, runner_, eyes, ahead, quat, attempt, room, back_out, miss, **k):
        rig.got.update(ahead=ahead, quat=quat, at=list(ctx.client.live))
        return 0

    monkeypatch.setattr(rlo, "_close_and_carry", close_and_carry)
    monkeypatch.setattr(rlo, "_way_back", lambda ctx_, cfg_, runner_, way_, q, press: rig.back.append(list(q)))
    runner = Runner(ctx.client, log_dir=tmp_path)
    code = rlo._grip_from_hold(ctx, cfg, runner, None, way, seen, None)
    rows = [json.loads(line) for f in sorted(tmp_path.glob("run-*.jsonl")) for line in open(f)]
    rig.tool, rig.held_z, rig.open_cmd, rig.K = tool, 0.40, open_cmd, K
    return code, rig, rows


def _pads_along(info):
    """The sent trajectory's (times, pads' heights) of an execution the rig flew (_ScaledPadsArm: joint 3 / K)."""
    from box_opening.runtime.stamps import secs

    pts = info["sent_traj"].points
    K = _ScaledPadsArm.K
    return np.array([secs(p.time_from_start) for p in pts]), np.array([float(p.positions[2]) / K for p in pts])


ONE_MOVE_TESTS = (
    "test_the_grip_from_the_press_rises_over_a_slow_apex_and_comes_down_in_one_execution_the_fingers_read_open",
    "test_fingers_not_read_open_by_the_gate_stop_the_one_move_there_held_and_the_way_down_flies_from_rest",
    "test_a_carry_still_to_plan_or_a_gate_first_asked_past_its_point_stop_the_one_move_and_go_on_as_before",
    "test_the_watch_still_stops_the_one_moves_way_down_on_the_lid",
    "test_with_the_one_move_off_the_grip_from_the_press_stands_at_the_rises_top_as_before",
)


@pytest.fixture(autouse=True)
def _the_one_move_on_for_its_own_tests(request, monkeypatch):
    """GRIP_ONE_MOVE is off by default since the safety review of 2026-12-07; its own tests fly it."""
    if request.node.name.split("[")[0] in ONE_MOVE_TESTS:
        monkeypatch.setattr(rlo, "GRIP_ONE_MOVE", True)


def test_the_grip_from_the_press_rises_over_a_slow_apex_and_comes_down_in_one_execution_the_fingers_read_open(
    ctx, monkeypatch, tmp_path
):
    """Owner 2026-12-07 (item 26): the rise and the way down ONE execution with no stand at the top — no wait for the
    arm to stand still, no second goal — the heights kept: up GRIP_RISE_M, the open sent once the pads are
    GRIP_OPEN_ABOVE_HELD_M over the hold, down the stroke's line to the grip's end; the stretch from where the open
    goes out to where the gate judges takes GRIP_OPEN_S at least; the gate passed with the fingers read open there;
    the way down's watch armed on the last stretch below it only; the close next, with the carry kept from before
    the press (nothing planned at the top)."""
    code, rig, rows = _one_move_rig(ctx, monkeypatch, tmp_path, opens_after=40)
    assert code == 0 and len(rig.executions) == 1 and ctx.client.stills == [] and rig.holds == [] and rig.back == []
    assert rig.got["ahead"] == ("LIFT", None, "AHEAD") and rig.finished == 1  # the carry kept: finish plans nothing
    t, z = _pads_along(rig.executions[0])
    up = z - rig.held_z
    assert up.max() == pytest.approx(rlo.GRIP_RISE_M, abs=1e-6)  # the rise's height kept
    assert z[-1] == pytest.approx(rlo.grip_lid_z(None, rig.held_z) - rlo.GRIP_BELOW_LID_M, abs=1e-6)
    apex = int(np.argmax(z))
    assert 0 < apex < len(z) - 1 and (np.diff(z[: apex + 1]) > 0).all() and (np.diff(z[apex:]) < 0).all()
    (one,) = (r for r in rows if r["leg"] == "grip_one_move")
    assert one["flown"] is True and one["passed"] is True and one["read_open"] is True and one["stopped"] is False
    assert one["window_s"] >= rlo.GRIP_OPEN_S and one["decide_mm"] >= 1000 * (rlo.GRIP_GATE_ABOVE_HELD_M + 0.002)
    t_up = np.interp(rlo.GRIP_OPEN_ABOVE_HELD_M + rlo.GRIP_OPEN_LAG_M, up[: apex + 1], t[: apex + 1])
    t_dec = one["decide"] * t[-1]
    assert t_dec - t_up >= rlo.GRIP_OPEN_S - 0.02  # (the samples' own between the two)
    assert np.interp(t_dec, t, z) - rig.held_z >= rlo.GRIP_GATE_ABOVE_HELD_M  # judged over the gate
    (opened,) = (r for r in rows if r["leg"] == "grip_open")
    assert opened["under_rise"] is True and opened["pads_z"] >= rig.held_z + rlo.GRIP_OPEN_ABOVE_HELD_M
    (watch,) = (r for r in rows if r["leg"] == "grip_watch")
    assert watch["one_move"] is True and watch["met"] is False and watch["still_timed_out"] is None
    names = [r["leg"] for r in rows if r.get("kind") == "motion"]
    assert names == ["grip:over"]


def test_fingers_not_read_open_by_the_gate_stop_the_one_move_there_held_and_the_way_down_flies_from_rest(
    ctx, monkeypatch, tmp_path
):
    """The fingers never read open: the motion stopped where the gate judges, over the gate (the hand never below
    GRIP_GATE_ABOVE_HELD_M over the hold with them not open), held at rest at the reference there, then today's
    way: the open joined, a wait for rest, the way down from there — fast, then slow, watched — and the close."""
    code, rig, rows = _one_move_rig(ctx, monkeypatch, tmp_path, opens_after=None)
    assert code == 0 and len(rig.executions) == 2 and rig.back == []
    (one,) = (r for r in rows if r["leg"] == "grip_one_move")
    assert one["stopped"] is True and "not open" in one["why"] and one["at"] >= one["decide"]
    (held,) = rig.holds
    assert held[2] / rig.K - rig.held_z >= rlo.GRIP_GATE_ABOVE_HELD_M  # stopped over the gate
    measured = [q[2] / rig.K for _t, _f, q, _k in rig.executions[0]["feedback_q"]]
    assert min(measured[len(measured) // 2 :]) - rig.held_z >= rlo.GRIP_GATE_ABOVE_HELD_M
    assert ctx.client.stills == [1]  # then from rest, as before
    assert ctx.client.exec_starts[1] == pytest.approx(held)
    names = [r["leg"] for r in rows if r.get("kind") == "motion"]
    assert names == ["grip:over", "grip:approach", "grip:down"]
    (watch,) = (r for r in rows if r["leg"] == "grip_watch")
    assert watch.get("one_move") is None and watch["met"] is False
    assert rig.got["ahead"] == ("LIFT", None, "AHEAD")


@pytest.mark.parametrize("why", ["plans left", "polled late"])
def test_a_carry_still_to_plan_or_a_gate_first_asked_past_its_point_stop_the_one_move_and_go_on_as_before(
    ctx, monkeypatch, tmp_path, why
):
    """The carry and home still to be planned at the top (none kept from before the press flies from here): the
    one move stops at its gate, they are planned with the arm standing there (CarrySearch.finish), then the way down
    from rest. The gate first asked past its point (what the execution hosted planned that long): stopped at once
    there, and on as before."""
    kw = {"plans_left": True} if why == "plans left" else {"first_poll": 0.95}
    code, rig, rows = _one_move_rig(ctx, monkeypatch, tmp_path, opens_after=1, **kw)
    (one,) = (r for r in rows if r["leg"] == "grip_one_move")
    assert one["stopped"] is True and rig.holds
    if why == "plans left":
        assert "still to be planned" in one["why"] and rig.finished == 1 and ctx.client.stills == [1]
        assert code == 0 and len(rig.executions) == 2
    else:
        # stopped at once, near the knob: no rise was measured (nothing polled on the way up), so no way down from
        # there — back to the look pose, the look to judge the knob, as a hand that did not rise clear goes
        assert "first asked at 95%" in one["why"] and one["first"] == pytest.approx(0.95)
        assert code == rlo._MISSED and rig.back and len(rig.executions) == 1


def test_the_watch_still_stops_the_one_moves_way_down_on_the_lid(ctx, monkeypatch, tmp_path):
    """The open fingertips meet the lid 12 mm over the way down's end: the one move's watch (the way down's, armed
    on its last stretch) sees the pads stop and the motion is cut there; the hand comes back up touch_rise_m from it
    before the close (_grip_at_touch), the carry planned from the way down's end not flown (planned from where the
    hand is)."""
    end = rlo.grip_lid_z(None, 0.40) - rlo.GRIP_BELOW_LID_M
    code, rig, rows = _one_move_rig(ctx, monkeypatch, tmp_path, opens_after=40, lid_at=end + 0.012)
    assert code == 0
    (one,) = (r for r in rows if r["leg"] == "grip_one_move")
    assert one["passed"] is True
    (watch,) = (r for r in rows if r["leg"] == "grip_watch")
    assert watch["one_move"] is True and watch["met"] is True
    (touched,) = (r for r in rows if r["leg"] == "grip_touch")
    assert touched["met_z"] == pytest.approx(end + 0.012, abs=0.004)
    names = [r["leg"] for r in rows if r.get("kind") == "motion"]
    assert names == ["grip:over", "grip:settle"] and rig.got["ahead"] is None


@pytest.mark.parametrize("off", ["switch", "no spot before", "grip touch"])
def test_with_the_one_move_off_the_grip_from_the_press_stands_at_the_rises_top_as_before(
    ctx, monkeypatch, tmp_path, off
):
    """GRIP_ONE_MOVE off, no spot chosen before the press, or GRIP_TOUCH off: the rise, the stand at its top, and the
    way down its own execution, as before (8d470b2)."""
    if off == "switch":
        monkeypatch.setattr(rlo, "GRIP_ONE_MOVE", False)
    elif off == "grip touch":
        monkeypatch.setattr(rlo, "GRIP_TOUCH", False)
    real = rlo._grip_from_hold

    def no_spot(ctx_, *a):
        ctx_.lid_spot = None
        return real(ctx_, *a)

    if off == "no spot before":  # (the rig chooses one: taken away as the grip begins)
        monkeypatch.setattr(rlo, "_grip_from_hold", no_spot)
    code, rig, rows = _one_move_rig(ctx, monkeypatch, tmp_path, opens_after=1)
    # the way down from rest (GRIP_TOUCH off: unwatched, no wait for rest, as before)
    assert code == 0 and len(rig.executions) == 2 and ctx.client.stills == ([] if off == "grip touch" else [1])
    names = [r["leg"] for r in rows if r.get("kind") == "motion"]
    assert names[0] == "grip:rise" and "grip:over" not in names
    ones = [r for r in rows if r["leg"] == "grip_one_move"]
    if off == "switch":
        assert ones == []
    else:
        assert ones[0]["flown"] is False and ones[0]["why"]
