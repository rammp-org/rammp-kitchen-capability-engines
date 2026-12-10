# ruff: noqa: T201 -- a command-line tool: it reports on stdout
"""Flow timing: the whole shelf-view grab, start to hand-back, on a virtual clock (no ROS, no arm).

The REAL state machine runs: shelf_view.ShelfView, base_follow.ApproachViews, pipeline.Pipeline
(its route cache, warm thread, hold and back-off), routes.plan (gen_1_5's chain, the real local
IK), base_follow's carry search, the move guard (move_guard.MoveGuard) and the item strategies
(strategies/can.py, cup.py, container.py). Fakes stand in for what needs the robot, each costing
virtual time from LATENCY (every entry says where its number comes from):

    node      the run before shelf view: the arm home check, base SHARED, the fridge front (SAM 3)
    views     the look-at scan (its plan, move, settle, SAM 3 detect) and the pan twitch's plans
    arm       a joint trajectory takes its own duration (path.t[-1] / speed_scale) plus the
              driver's overhead; its monitor is polled at 50 Hz, as the driver's
    CPU       every local IK call (kin.Chain.ik) and every body check (per densified point)
              costs what it cost on the robot under load (calibrated from the 12-09 log)
    grasps    #142's can grab, drinking's cup grab, microwave_grab's take-out: their phases timed
              from the log (or assumed, said so)
    chair     odometry follows the commanded speed with a first-order lag
    user      selects after `select_s`, chooses at a hold after `choice_s` (both human: excluded
              from machine time), taps a candidate of a pick on screen after `choice_s`, pulls
              the stick back when the back-off guide shows, centres it when the carry starts
    recovery  grab_recovery's own steps run (the look's decision, the views checked while the arm
              moves out, the retarget, the re-grasp, the pick); the wrist look (look_items) costs
              a scan's SAM 3 detect and sees what the scenario says (`looks`)

Threads run on the clock as discrete events: a thread runs to its end when started, on its own
copy of the clock; join() and is_alive() answer by that copy's end time.

    uv run --no-project --with numpy --with scipy --with pytest --with pillow --with matplotlib \
        python3 capabilities/fridge_peering_mode/tools/flow_timing.py [out_dir]

prints each scenario's timeline and writes <out_dir>/flow_timing.png (a Gantt) and .json.
test/test_flow_timing.py is the budget: every scenario's machine time under BUDGET_S.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import threading
import time as _time
import types
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

CAP = Path(__file__).resolve().parents[1]
REPO = CAP.parents[1]
for _p in (CAP / "test", CAP, REPO / "shared" / "ramms_ui_tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import test_lookat  # noqa: E402,F401 -- stubs rammp_arm and capability_engine when not installed
from fridge_peering_mode import base_follow as bf  # noqa: E402
from fridge_peering_mode import body_layers as bl  # noqa: E402
from fridge_peering_mode import failures, routes  # noqa: E402
from fridge_peering_mode import grab_recovery as gr  # noqa: E402
from fridge_peering_mode import level as lvl  # noqa: E402
from fridge_peering_mode import move_guard as mg  # noqa: E402
from fridge_peering_mode import pipeline as pl  # noqa: E402
from fridge_peering_mode import shelf_grab as sg  # noqa: E402
from fridge_peering_mode import shelf_view as sv  # noqa: E402
from fridge_peering_mode import strategies as st  # noqa: E402
from fridge_peering_mode.items import Item  # noqa: E402

# what the code does now where the harness models it rather than running it (arm_views' scan
# and twitch are fakes here): each cut's flag, True since its commit; run(opts=) sets them back
CODE = {
    "lookat_lazy": True,  # _lookat_attempts ranks the least-shifted candidate's goals first
    "twitch_background": True,  # the twitch's cuRobo checks in its thread (Twitcher.prepare)
    "lookat_early": True,  # lookat_early.py: a kept look-at sent at the front's capture
    # the cup's 12-09 cuts (cup_grab.py): its lines cruise at their mps (cruise_plan); the fingers
    # close from the look on (_Closing); the arm-shape search on the nominal handle while the arm
    # moves (prepare); the few cm to the measured pre by a joint line, not cuRobo (leg)
    "cup_cruise": True,
    "cup_fingers_early": True,
    "cup_prep": True,
    "cup_leg": True,
    # reviewer-9's serial pieces: the route cache paused from the Grab press to the grab's end
    # (RouteCache.pause), a failure's bundle written in its own thread (Pipeline._refuse), the
    # container's take-out planned in warm while the arm moves (shelf_grab.take_out_ahead)
    "cache_pause": True,
    "bundle_thread": True,
    "takeout_ahead": True,
}
# what is not the code's: Alex's calls still open, for what-if runs (run(opts=)); off by default
WHAT_IF = {
    "near_person_mps": None,  # the move out's tool speed near the person (routes.Pace's 0.12)
    "contention": None,  # CPU costs x this while the route cache, warm and the UI run together
    "recovery_look_extra_s": None,  # each recovery look's SAM 3 this much slower
}
# reviewer-9's "likely under-counted on the real Jetson": each row's change (opts, latencies) run
# on every scenario and all together (the worst case). Reported, not a budget (test_flow_timing)
SENSITIVITY = {
    "contention x1.5": ({"contention": 1.5}, {}),  # route_cache + warm + the UI (176% CPU)
    "SAM 3 +1.5 s per recovery look": ({"recovery_look_extra_s": 1.5}, {}),
    "non-home start +7.6 s": ({}, {"home_check": 7.6}),  # 4 of 27 runs homed 2.9-7.6 s
    "driver handoffs 0.6 s": ({}, {"exec_overhead": 0.6}),  # ee_twist/trajectory 0.4-0.9 s
}
LOOKAT_CANDIDATES = 13  # poses.lookat_candidates: p0, then 6 directions at 2 shifts
GO_TO_SPEED_SCALE = 0.3  # rammp_arm's: the logged and assumed cuRobo moves ran at it
BUDGET_S = 60.0  # Alex 12-09: the whole task, failures included, under a minute of machine time
URDF = (CAP / "test" / "gen_1_5_arm.urdf").read_text()
TOOL_Z = 0.134  # rammp_arm.TOOL_Z: the tool point past the flange
# the 12-09 run-27 scan (snorlax 15:40:54, /tmp/fpm_model/20261209-154054.json): the fridge front
# and the five items it found, as the robot logged them
SCENE = CAP / "test" / "flow_scene_20261209-154054.json"


# ------------------------------------------------------------------ latencies


@dataclass(frozen=True)
class Lat:
    s: float
    kind: str  # "measured" (robot log or here), "computed" (from code), "assumed"
    source: str


# Jetson under load (12-09: load average 20, the feed drawing in-process at 24 Hz): the
# same CPU work against this Mac. Calibrated on the log: run 27's carry search (24 level_carry
# yaws, 14.8 s on the robot) is 1.1 s here (13x); 12-09's pre-grasp IK in its own process, 2.0 s
# idle and 9.8 s at load 20 (4.9x on the robot alone); run 27's guided route, 3.3 s on the robot
# (with the gripper's open command before it) for 0.105 s here (31x, an upper bound).
CPU_SCALE = {"central": 15.0, "pessimistic": 31.0}
MAC_IK_CALL_S = 0.105 / 122  # routes.plan of run 27's can here: 0.105 s for 122 IK calls

LATENCY = {
    # the node, before shelf view (log: 'base SHARED in x s, front held in y s', 27 runs)
    "home_check": Lat(0.0, "measured", "log: 23 of 27 runs start home (startup median 0.0 s)"),
    "base_shared": Lat(0.42, "measured", "log: 'base SHARED in' 0.12-0.54 s, median 0.42"),
    "front_measure": Lat(2.9, "measured", "log: 'front held in' 2.27-4.08 s, median 2.9"),
    # the look-at scan (log: 'scan times (s)', 24 runs; runs 13/19/27)
    "lookat_setup": Lat(0.3, "measured", "log scan times: setup 0.09-0.17 + world 0.05-0.22"),
    "lookat_rank": Lat(
        6.1,
        "measured",
        "log scan times: plan 5.3-9.0 s (median 6.7) less cuRobo; "
        "lazy (CODE): 1/13 of it, computed",
    ),
    "curobo_plan": Lat(0.58, "measured", "log: plan_to_joints answered 0.41-0.63 s (median .56)"),
    "lookat_move": Lat(4.36, "measured", "log scan times: move 4.31-4.37 s (31 points, 4.1 s)"),
    "lookat_travel": Lat(
        0.419, "measured", "rad: the look-at's largest joint turn, 24 deg (reviewer-6 on the log)"
    ),
    "lookat_points": Lat(31, "measured", "log: the look-at trajectory's points (31)"),
    "front_capture": Lat(
        0.5, "computed", "front_measure's 15 depth frames (front_check_frames) at 30 Hz"
    ),
    "settle": Lat(0.30, "measured", "log scan times: settle 0.30-0.31"),
    "sam3_detect": Lat(2.24, "measured", "log scan times: detect 1.76-2.66 s (sam3_wait ~1)"),
    "scan_items": Lat(0.9, "measured", "log scan times: depth 0.0-0.42 + items 0.59-0.97"),
    "twitch_plan": Lat(0.58, "measured", "log: pan twitch 'N of N item(s) in' 3.2-3.9 s"),
    "twitch_back": Lat(0.4, "assumed", "twitch.duration_for: 0.3 s floor, 4 deg at 15 deg/s"),
    # the arm
    "exec_overhead": Lat(0.12, "measured", "log: a move's next event 0.1-0.15 s after its end"),
    "home_move_a": Lat(1.68, "computed", "fit to log home moves: 2.07 s (7 deg), 8.5 s (123)"),
    "home_move_per_deg": Lat(0.0556, "computed", "the same fit, s per degree of largest joint"),
    # CPU per unit, on the robot
    "body_check_per_pt": Lat(
        0.0027,
        "measured",
        "log: run 13/19/27 route checks 818/669/647 pts in 2.2/1.8/1.36 s; "
        "0.40 ms/pt here in the arm test image (6.8x)",
    ),
    # #142's can grab from its pre-grasp (presolve_here), log runs 19 and 27
    "can_checks": Lat(0.1, "assumed", "can_reach, gripper_ahead (hulls built by warm)"),
    "can_wrist_follow": Lat(
        0.10,
        "measured",
        "presolve_here's push/raise follow: 0.10 s in the arm "
        "test image (#142 e3ad20f), x CPU scale",
    ),
    "can_push": Lat(4.5, "measured", "log: ee_twist push opens-closes 4.5 s (8 cm at 2 cm/s)"),
    "can_close": Lat(0.9, "measured", "log: 'fingers stopped on it' 0.8-0.9 s after the push"),
    "can_raise": Lat(1.1, "measured", "log: raise stream 1.08-1.1 s"),
    "can_pre_move": Lat(0.5, "assumed", "#142's view->pre-grasp plan when already there"),
    "can_warm": Lat(2.5, "measured", "log: first gripper hull + tool model 2.45-2.9 s"),
    # drinking's cup grab from the pre-look (log run 6, cup_2, the old corridor)
    "cup_warm": Lat(3.0, "assumed", "rammp_drinking + microwave_grab imports"),
    "cup_look": Lat(2.3, "measured", "log run 6: SAM 3 on the handle prompts 2.32 s"),
    "cup_handle": Lat(2.7, "measured", "log run 6: drinking's handle.find 2.24 + 0.48 s"),
    "cup_plan": Lat(8.6, "measured", "log run 6: world, IK seeds and two cuRobo plans 8.6 s"),
    # its split (log 1796825341-349): shape 1 cuRobo GRAPH_FAIL at 347.7 (0.41 s), shape 2's way
    # checks and goal test 347.74-349.05, its cuRobo 0.56 s; before shape 1's cuRobo 6.2 s
    "cup_shape": Lat(1.3, "measured", "log: one arm shape's way checks + goal test 1.3 s"),
    "cup_curobo_2": Lat(0.97, "measured", "log: the two plan_to_joints 0.41 + 0.56 s"),
    "cup_preview": Lat(0.3, "measured", "log: the body check's two previews 349.62-349.91"),
    "cup_ik_share": Lat(0.7, "assumed", "of the 5.0 s before the shapes: the 28 IK solves' share"),
    "cup_fingers": Lat(2.4, "measured", "log: the previews to the plan's send, the fingers 2.4 s"),
    "cup_pre_move": Lat(1.5, "assumed", "cuRobo's few cm from the pre-look to the measured pre"),
    "cup_leg_m": Lat(0.06, "assumed", "the pre-look to the measured pre: look_back 5 cm + ~2"),
    # drinking 40697ba + cup_grab.SITE: pre 0.145 off the window's face, inside 0.012; fast at
    # approach_fast_mps 0.04 until the fingertips (0.048) are slow_within_m 0.030 off it
    "cup_fast_m": Lat(0.067, "computed", "0.145 - (0.048 + 0.030), drinking + SITE"),
    "cup_fast_mps": Lat(0.04, "computed", "drinking.grasp.approach_fast_mps"),
    "cup_slow_m": Lat(0.066, "computed", "(0.048 + 0.030) - 0.012, drinking + SITE"),
    "cup_slow_mps": Lat(0.010, "computed", "SITE drinking.grasp.approach_mps"),
    "line_settle": Lat(0.5, "computed", "microwave_grab place_motion.SETTLE_AFTER_S per line"),
    "cup_lock": Lat(2.6, "measured", "log run 6: insert end to 'the fingers opened' 2.6 s"),
    # drinking's lift (cup_grab._lift): grab_cup_lift_m 0.02 at lift_mps 0.08, its line's settle,
    # one read of the fingers (check_held); no _lift_still (lift_check off, not opened fully)
    "cup_lift_m": Lat(0.02, "computed", "grab_cup_lift_m"),
    "cup_lift_mps": Lat(0.08, "computed", "drinking.grasp.lift_mps"),
    "cup_held_read": Lat(0.05, "assumed", "check_held: one /gripper_state read"),
    # microwave_grab's take-out (the container's fallback): no robot run in the log
    "detect_probe": Lat(2.0, "computed", "container.SERVER_WAIT_S: detect_brim's server wait"),
    "takeout_plan": Lat(5.0, "assumed", "3 cuRobo plans + cavity checks; README: 60-90 s action"),
    "takeout_approach": Lat(3.0, "assumed", "the pre-look to the pre-grasp at go_to 0.3"),
    "takeout_insert": Lat(2.0, "assumed", "reach_in at insert_speed 0.16 m/s, ramps"),
    "takeout_close": Lat(1.0, "assumed", "GRIP_CLOSE at speed 1.0 (GRIP_WAIT_S 4 s at most)"),
    "takeout_lift": Lat(1.5, "computed", "take_lift 2-4 cm at take_lift_speed 0.05 m/s peak"),
    # the recovery (grab_recovery.py)
    "can_reopen": Lat(0.9, "assumed", "can.miss_check's reopen to GRIP_OPEN: as the close, 0.9 s"),
    "view_joint_deg": Lat(
        25.0,
        "assumed",
        "deg: a better view at VIEW_MAX_JOINT_DEG (the scene's own views turn a joint 31-55 deg: "
        "none passes, the scenario's view is assumed at the limit)",
    ),
    "bundle_write": Lat(
        0.018, "measured", "failures.write here (640x400 wrist, 800-point path), " "x CPU scale"
    ),
    # the chair and the user
    "chair_tau": Lat(0.25, "assumed", "the MIB follows a commanded speed, first order"),
    "user_reaction": Lat(0.5, "assumed", "the user moves the stick this long after the guide"),
    "tap_to_grab": Lat(
        1.5, "assumed", "the user taps the item (it highlights) this long before Grab"
    ),
    "hand_back": Lat(0.75, "measured", "log: 'base: released' to 'handed back' 0.6-0.9 s"),
}


# ------------------------------------------------------------------ the clock and its threads


class Clock:
    """Virtual time. fork() gives a thread its own copy (a stack: threads in threads)."""

    def __init__(self):
        self.t = 0.0
        self._stack = []
        self.free = 0  # >0: CPU costs not charged (a fake's own IK)
        self.lane = ["main"]
        self.penalty = None  # (t) -> factor on CPU costs at t (SENSITIVITY's contention)
        self.warm = []  # [t0, t1]: the warm threads' runs (t1 None while running)

    def now(self) -> float:
        return self._stack[-1] if self._stack else self.t

    def advance(self, s: float) -> None:
        s = max(0.0, float(s))
        if self._stack:
            self._stack[-1] += s
        else:
            self.t += s

    sleep = advance

    def work(self, s: float) -> None:
        if not self.free:
            self.advance(s * (self.penalty(self.now()) if self.penalty else 1.0))

    def warm_at(self, t: float) -> bool:
        return "warm" in self.lane or any(t0 <= t < (t1 if t1 is not None else math.inf)
                                          for t0, t1 in self.warm)  # fmt: skip

    def fork(self, lane: str) -> None:
        self._stack.append(self.now())
        self.lane.append(lane)

    def unfork(self) -> float:
        self.lane.pop()
        return self._stack.pop()


CLOCK: Clock | None = None  # the running harness's (VThread's)
TL = None  # the running harness's Timeline


class VThread:
    """threading.Thread on the virtual clock: the target runs to its end at start()."""

    def __init__(self, group=None, target=None, name=None, args=(), kwargs=None, daemon=None):
        self._target, self._args, self._kw = target, args, kwargs or {}
        self.name, self.daemon, self.done_at, self.error = name or "thread", daemon, None, None

    def start(self):
        c = CLOCK
        c.fork(self.name)
        t0 = c.now()
        run = [t0, None]
        if self.name == "warm":
            c.warm.append(run)
        try:
            if self._target is not None:
                self._target(*self._args, **self._kw)
        except BaseException as exc:  # noqa: BLE001 -- as a thread's: reported, not raised
            self.error = exc
        finally:
            TL.span(self.name, self.name, t0, c.now(), "cpu")
            self.done_at = run[1] = c.unfork()

    def is_alive(self) -> bool:
        return self.done_at is None or CLOCK.now() < self.done_at - 1e-9

    def join(self, timeout=None):
        if self.done_at is None:
            return
        wait = max(0.0, self.done_at - CLOCK.now())
        CLOCK.advance(wait if timeout is None else min(float(timeout), wait))


# ------------------------------------------------------------------ the timeline

CATS = ("node", "perception", "compute", "arm", "chair", "wait", "human")


@dataclass
class Span:
    lane: str
    name: str
    t0: float
    t1: float
    cat: str


@dataclass
class Timeline:
    spans: list = field(default_factory=list)
    _open: dict = field(default_factory=dict)  # lane -> (name, t0, cat)

    def mark(self, name: str, cat: str = "wait", lane: str | None = None) -> None:
        """A new phase on the lane (the clock's current), ending the one before."""
        lane = lane or CLOCK.lane[-1]
        now = CLOCK.now()
        self.end(lane, now)
        self._open[lane] = (name, now, cat)

    def end(self, lane: str, now: float | None = None) -> None:
        now = CLOCK.now() if now is None else now
        got = self._open.pop(lane, None)
        if got is not None and now > got[1] + 1e-9:
            self.spans.append(Span(lane, got[0], got[1], now, got[2]))

    def span(self, lane, name, t0, t1, cat) -> None:
        if t1 > t0 + 1e-9:
            self.spans.append(Span(lane, name, t0, t1, cat))

    def main(self) -> list:
        return [s for s in self.spans if s.lane == "main"]


# ------------------------------------------------------------------ fakes


def phase(name, s, cat="arm"):
    TL.mark(name, cat)
    CLOCK.advance(s)


def costed(fn, per_call):
    def call(*a, **k):
        out = fn(*a, **k)
        CLOCK.work(per_call)
        return out

    return call


@contextlib.contextmanager
def free():
    CLOCK.free += 1
    try:
        yield
    finally:
        CLOCK.free -= 1


class Arm:
    """The driver: a trajectory takes its duration (+ overhead), its monitor polled at 50 Hz (true
    stops it where it is); ee_state by the chain's FK. Every point it ran is kept (the recorder)."""

    POLL_S = 0.02

    def __init__(self, lv, q0, lat):
        self.lv, self.q, self.lat = lv, np.asarray(q0, dtype=float).copy(), lat
        self.grip = 0.0
        self.ran = []  # (t, q) as the arm went
        self.label = lambda: ("", "")

    def raw_joints(self):
        return self.q.copy()

    def tool(self, q=None):
        return self.lv.cameras(np.asarray(self.q if q is None else q, dtype=float)[None])[0]

    def ee_state(self):
        from scipy.spatial.transform import Rotation

        T = self.lv.chain.fk(self.q[None])[0]
        return types.SimpleNamespace(
            position=T[:3, 3], orientation=Rotation.from_matrix(T[:3, :3]).as_quat(),
            force=(0.0, 0.0, 0.0), linear=(0.0, 0.0, 0.0), age_s=0.0,
        )  # fmt: skip

    def get_state(self):
        from scipy.spatial.transform import Rotation

        T = self.tool()
        return {"ee_pos": [*T[:3, 3], *Rotation.from_matrix(T[:3, :3]).as_quat()], "q": self.q}

    def robot_description(self):
        return URDF

    def gripper(self, v, *a, **k):
        self.grip = float(v)
        return True

    def gripper_state(self):
        return types.SimpleNamespace(position=self.grip)

    def set_obstacles(self, boxes):
        pass

    def plan_to_joints(self, q_goal, start, *a, **k):
        """cuRobo's plan (its logged latency) to q_goal: a straight joint line lasting
        can_pre_move at the driver's speed scale (GuardedArm.go_to_joint_config sends it)."""
        import rammp_arm

        phase("grasp: cuRobo to the pre-grasp", self.lat["curobo_plan"].s, "compute")
        T = max(0.05, self.lat["can_pre_move"].s - self.lat["exec_overhead"].s)
        T *= float(rammp_arm.GO_TO_SPEED_SCALE)
        q0, q1 = np.asarray(start, dtype=float), np.asarray(q_goal, dtype=float)
        return types.SimpleNamespace(success=True, message="", t=np.array([0.0, T]),
                                     q=np.array([q0, q1]), qd=np.zeros((2, len(q0))))  # fmt: skip

    def move_to(self, q, seconds):
        """A streamed move (a fake grasp's push or raise): the joints to q over `seconds`."""
        q0, q = self.q.copy(), np.asarray(q, dtype=float)
        n = max(1, int(seconds / self.POLL_S))
        for k in range(1, n + 1):
            CLOCK.advance(seconds / n)
            self.q = q0 + (q - q0) * k / n
            self.ran.append((CLOCK.now(), self.q.copy()))

    def execute_joint_trajectory(self, names, points, speed_scale=1.0, monitor=None, **kw):
        points = list(points)
        kind, label = self.label()
        TL.mark(label or "a joint trajectory", "arm")
        scale = float(speed_scale or 1.0)
        t = np.array([float(p[0]) for p in points]) / max(scale, 1e-3)
        q = np.array([np.asarray(p[1], dtype=float) for p in points])
        T = float(t[-1])
        tau = 0.0
        while True:
            tau = min(T, tau + self.POLL_S)
            CLOCK.advance(self.POLL_S if tau < T else max(0.0, T - (tau - self.POLL_S)))
            self.q = np.array([np.interp(tau, t, q[:, j]) for j in range(q.shape[1])])
            self.ran.append((CLOCK.now(), self.q.copy()))
            if tau >= T:
                break
            if monitor is not None and monitor():
                break
        CLOCK.advance(self.lat["exec_overhead"].s)
        return types.SimpleNamespace(error_code=0, error_string="")


class Corridor:
    """base_follow.SimCorridor (pybullet) for the drive-in's ride check: clear everywhere, each
    pose costing three body-check points (the fridge, the seat and the person; assumed)."""

    def __init__(self, *a, **k):
        pass

    def clearance(self, q, b):
        CLOCK.work(3 * LATENCY["body_check_per_pt"].s)
        return 1.0, ""

    def close(self):
        pass


class Recorder:
    """base_follow.JointRecorder on the fake arm: the points it ran inside the block."""

    def __init__(self, arm):
        self.arm, self.rec = arm, []

    def __enter__(self):
        self._k = len(self.arm.ran)
        return self

    def __exit__(self, *exc):
        self.rec = [(t, q, 0.0) for t, q in self.arm.ran[self._k :]]


class Base:
    """The chair: odometry follows the commanded forward speed (first order, chair_tau)."""

    def __init__(self, tau):
        self.tau, self.x, self.v, self.cmd, self.t = tau, 0.0, 0.0, 0.0, 0.0

    def _step(self):
        now = CLOCK.now()
        dt = max(0.0, now - self.t)
        a = 1.0 - math.exp(-dt / self.tau) if self.tau > 0 else 1.0
        v1 = self.v + (self.cmd - self.v) * a
        self.x += 0.5 * (self.v + v1) * dt
        self.v, self.t = v1, now

    def wait(self, ctx, timeout_s=2.0):
        return True

    def odometry(self):
        self._step()
        return (self.x, 0.0, 0.0), 0.0

    def drive(self, vx, wz=0.0):
        self._step()
        self.cmd = float(vx)

    def stop(self):
        self.drive(0.0)

    def profile(self):
        return 0  # LOW (MIB_PROFILES[0]: 0.35 m/s either way)


class User:
    """shelf_view's Io and the user: a tap on `target` and Grab `select_s` after the items show;
    at a hold, `choices` one by one after `choice_s`; the stick by `mode` (the harness sets it as
    the flow changes): forward on a drive-in, back on a back-off, centred otherwise."""

    def __init__(self, target, lat, select_s, choice_s, choices=()):
        self.target, self.lat = target, lat
        self.select_s, self.choice_s = float(select_s), float(choice_s)
        self.choices = list(choices)
        self.mode, self.mode_t = "", 0.0
        self.choosing_since = self.held_since = None
        self.pending, self.tap = [], None
        self.picking = None  # (since, the candidate tapped): a pick on screen showing
        self.armed = True  # the user selects once per visit to the shelf view
        self.tapped_visit = False  # the item tapped (highlighted) in this visit
        self.human = []  # (t0, t1, what): the user's decisions (not machine time)
        self.screens = []

    def set_mode(self, mode):
        self.mode, self.mode_t = mode, CLOCK.now()
        self._drive_stick = 1.0

    def now(self):
        return CLOCK.now()

    def sleep(self, s):
        CLOCK.advance(s)
        if CLOCK.now() > 600.0:
            raise RuntimeError("the run did not end in 600 s")

    def checkpoint(self):
        pass

    def progress(self, *a, **k):
        pass

    def info(self, msg):
        pass

    warn = info

    def base_lost(self):
        return ""

    def show(self, screen):
        now = CLOCK.now()
        self.screens.append(screen.phase)
        if screen.phase == sv.CHOOSING and self.armed and self.choosing_since is None:
            self.choosing_since = now
            TL.mark("choosing (human)", "human", "main")
        if screen.phase == pl.HELD and self.held_since is None:
            self.held_since = now
            TL.mark("hold: the user chooses (human)", "human", "main")
        if screen.phase == gr.PICKING and self.picking is None:  # the first candidate tapped
            self.picking = (now, screen.items[0].item_id)
            TL.mark("pick on screen: the user taps (human)", "human", "main")
        if self.mode == "drive" and screen.phase == "approaching":
            msg = str(screen.message or "")
            if msg.startswith(("In range", "Grabbing")):
                self._drive_stick = 0.0
            elif msg.startswith("Too close"):
                self._drive_stick = -0.3
            elif msg.startswith("Forward"):
                self._drive_stick = 0.5

    def stick(self):
        late = CLOCK.now() - self.mode_t >= self.lat["user_reaction"].s
        if self.mode == "drive" and late:
            return (0.0, getattr(self, "_drive_stick", 1.0))
        if self.mode == "back" and late:
            return (0.0, -1.0)
        return (0.0, 0.0)

    def button(self):
        now = CLOCK.now()
        if self.pending:
            return self.pending.pop(0)
        if self.choosing_since is not None:
            # the item tapped (highlighted: the route cache's prefer) tap_to_grab before Grab
            took = now - self.choosing_since
            if not self.tapped_visit and took >= self.select_s - self.lat["tap_to_grab"].s:
                self.tap, self.tapped_visit = self.target, True
            if took >= self.select_s:
                self.human.append((self.choosing_since, now, "selection"))
                self.choosing_since, self.armed, self.tapped_visit = None, False, False
                return sv.GRAB
        if self.held_since is not None and now - self.held_since >= self.choice_s:
            self.human.append((self.held_since, now, "recovery choice"))
            self.held_since = None
            choice = self.choices.pop(0) if self.choices else sv.BACK_OUT
            if choice == sv.BACK_OUT:  # then the shelf view again: the same item, Grab again
                self.choosing_since, self.armed = None, True
            return choice
        return None

    def tapped(self):
        if self.picking is not None and CLOCK.now() - self.picking[0] >= self.choice_s:
            (t0, iid), self.picking = self.picking, None
            self.human.append((t0, CLOCK.now(), "pick on screen"))
            return iid
        t, self.tap = self.tap, None
        return t

    def hand_back(self):
        CLOCK.advance(self.lat["hand_back"].s)
        return ""


class ScanViews:
    """arm_views' PanViews for the harness: the look-at scan and the twitch's plans cost their
    logged times; home is cuRobo's plan and a move timed by the largest joint's travel."""

    moves_arm = False

    def __init__(self, arm, lv, front, items, cfg, lat, io, opts, kept=False):
        self._arm, self._level, self._T_cam_G = arm, lv, np.eye(4)
        self._raw = arm  # the driver (ApproachViews wraps _arm in the guard)
        self._front, self._items, self.lat, self.opts = front, items, lat, opts
        self._cfg = {}
        self.home_joints = np.asarray(cfg["home_joints_rad"], dtype=float)
        self._world, self._base_ok, self.grab_execute = None, (lambda: None), True
        self._rows, self._twitch, self._scanner, self.grab_why = [], None, None, ""
        self._ctx = types.SimpleNamespace(checkpoint=io.checkpoint, progress=io.progress,
                                          cancelled=lambda: False)  # fmt: skip
        self._lookup = lambda a, b: np.eye(4)
        self.lookat_q = np.asarray(routes.DIRECT_PATH_Q[0], dtype=float)
        self.lookat_joint_speed = float(cfg.get("lookat_joint_speed_rad_s", 0.0))
        self.curobo_speed = float(cfg.get("curobo_speed_scale", GO_TO_SPEED_SCALE))
        self.kept = kept
        self.early_at = None  # lookat_early: when the kept look-at was sent (the front's capture)

    def _execute(self, plan, label, speed_scale=None, monitor=None):
        res = self._arm.execute_joint_trajectory(
            None, [(float(t), q, qd) for t, q, qd in zip(plan.t, plan.q, plan.qd, strict=True)],
            speed_scale=speed_scale, monitor=monitor,
        )  # fmt: skip
        if res.error_code != 0:
            raise bf.EngineError("refused", f"{label}: {res.error_string}")

    def lookat_move_s(self) -> float:
        """The look-at's move: the logged 4.36 s at lookat_speed, or (lookat_joint_speed_rad_s)
        its largest joint's min-jerk travel at that peak (arm_views._lookat_run_scale)."""
        L = self.lat
        if self.lookat_joint_speed <= 0.0:
            return L["lookat_move"].s
        go = 1.875 * L["lookat_travel"].s / self.lookat_joint_speed
        return min(go, L["lookat_move"].s - L["exec_overhead"].s) + L["exec_overhead"].s

    def scan(self):
        L = self.lat
        phase("look-at: setup, world", L["lookat_setup"].s, "compute")
        n = int(L["lookat_points"].s)
        if self.early_at is not None:  # lookat_early: sent at the front's capture, checked now
            phase("look-at: the front checks the move sent early", n * L["body_check_per_pt"].s,
                  "compute")  # fmt: skip
            end = self.early_at + n * L["body_check_per_pt"].s + self.lookat_move_s()
            TL.span(
                "lookat_early", "look-at: sent at the front's capture", self.early_at, end, "arm"
            )
            phase("look-at: the rest of the early move", max(0.0, end - CLOCK.now()), "arm")
            self._raw.q = self.lookat_q.copy()
            self._scan_rest()
            return list(self._items)
        if self.kept:  # lookat_cache: why_not and the guard's body check of the kept path
            phase("look-at: the kept plan verified", n * L["body_check_per_pt"].s, "compute")
        elif self.opts["lookat_lazy"]:  # arm_views._lookat_attempts: candidate 0 ranked first
            n = LOOKAT_CANDIDATES
            phase("look-at: plan (goal search)", L["lookat_rank"].s / n, "compute")
            phase("look-at: plan (cuRobo)", L["curobo_plan"].s, "compute")
        else:
            phase("look-at: plan (goal search)", L["lookat_rank"].s, "compute")
            phase("look-at: plan (cuRobo)", L["curobo_plan"].s, "compute")
        phase("look-at: move", self.lookat_move_s(), "arm")
        self._raw.q = self.lookat_q.copy()
        self._scan_rest()
        return list(self._items)

    def _scan_rest(self):
        L = self.lat
        phase("scan: settle", L["settle"].s, "arm")
        phase("scan: SAM 3 detect", L["sam3_detect"].s, "perception")
        phase("scan: depth, items", L["scan_items"].s, "perception")
        TL.mark("shelf view: rows", "compute")

    def prepare(self, rows, order):
        self._rows = list(rows)
        n = sum(len(r.items) for r in rows)
        if not self.opts["twitch_background"]:
            phase(f"pan twitch: {n} cuRobo plans", n * self.lat["twitch_plan"].s, "compute")
        else:  # checked in its thread; a route cached before its goal starts at the centre
            self._twitch = _TwitchAtPress(self._raw, self.lookat_q, self.lat)
        TL.mark("first row", "compute")
        return {}

    def show_row(self, row_id):
        return 0.0

    def view(self, row, selected):
        return None, None

    def start_redetect(self, row):
        pass

    def take_redetect(self):
        return None

    def close(self):
        pass

    def home(self):
        q = self._raw.raw_joints()
        turn = math.degrees(float(np.max(np.abs(routes._wrapped(self.home_joints - q)))))
        if turn < 3.0:
            return
        phase("home: cuRobo plan", self.lat["curobo_plan"].s, "compute")
        T = self.lat["home_move_a"].s + self.lat["home_move_per_deg"].s * turn
        T *= GO_TO_SPEED_SCALE / self.curobo_speed  # the fit's moves ran at go_to_speed_scale
        phase(f"home: move ({turn:.0f} deg)", T, "arm")
        self._raw.q = self.home_joints.copy()


class _TwitchAtPress:
    """twitch.Twitcher in the background (CODE["twitch_background"]) as the press sees it: no
    goals (the cache's routes start at the centre: the worst case), the arm turned toward the
    selection (4 deg on the wrist), and brought back to the route's start by the twitch's own
    short move (Twitcher.go_to) once the route is in hand."""

    def __init__(self, arm, q_centre, lat):
        self.arm, self.lat = arm, lat
        self.q_centre, self.goals = np.asarray(q_centre, dtype=float), {}

    def stop(self):
        self.arm.q = self.q_centre + np.radians([0, 0, 0, 0, 0, 0, 4.0])

    def go_to(self, q):
        phase("press: the twitch back to the route's start", self.lat["twitch_back"].s, "arm")
        self.arm.q = np.asarray(q, dtype=float).copy()
        return True


# ------------------------------------------------------------------ the grasps (their phases)


def _ik_to(arm, p_to, steps=12):
    """The arm's joints with the tool moved to p_to (the chain's local IK, uncharged)."""
    with free():
        T = arm.tool()
        q = arm.q.copy()
        for k in range(1, steps + 1):
            G = T.copy()
            G[:3, 3] = T[:3, 3] + (np.asarray(p_to) - T[:3, 3]) * k / steps
            got, _ = arm.lv.goal(G, q)
            if got is None:
                return q
            q = q + routes._wrapped(np.asarray(got) - q)
        return q


class Grasps:
    """sg.grab_selected and cup_grab.grab_cup as their phases. `outcomes`: per call, "ok",
    "refuse" (GrabRefused: off where the scan saw it, nothing moved), "unseen" (GrabRefused: not
    seen at the last look), "fail" (GrabFailed: a force after the push) or "miss" (the can's
    miss_check: closed on nothing, reopened, GrabFailed with shelf_grab.MISSED)."""

    def __init__(self, lat, cpu, outcomes=()):
        self.lat, self.cpu, self.outcomes, self.calls = lat, cpu, list(outcomes), 0
        self.opts = {**CODE}
        self.prep_done_at = None  # the cup's search on the nominal handle (its thread) done
        self.here = []  # shelf_grab._HERE: (item_id, joints) of each push/raise follow solved

    def solved(self, item, q):
        q = np.asarray(q, dtype=float)
        return any(i == item.item_id and float(np.max(np.abs(q - qs))) <= sg.HERE_TOL_RAD
                   for i, qs in self.here)  # fmt: skip

    def presolve_ahead(self, item, front, cfg, q_pre, urdf, above=None, libs=None, measure=None):
        """shelf_grab.presolve_ahead in the can's warm: the follow's cost, in warm's thread, and
        (`measure`) the push's and raise's predicted joints body-checked and remembered."""
        CLOCK.work(self.lat["can_wrist_follow"].s * self.cpu)
        self.here.append((item.item_id, np.asarray(q_pre, dtype=float)))
        if measure is not None:
            for q in self.streams(q_pre):
                measure(q, remember=True)
        return ""

    def take_out_ahead(self, item, front, cfg, arm, q0, above=None, world=None, libs=None,
                       log=None, checkpoint=None):  # fmt: skip
        """shelf_grab.take_out_ahead in the container's warm (no detect_brim): the take-out's plan
        from the move out's end joints, its cost on warm's thread."""
        CLOCK.advance(self.lat["takeout_plan"].s)
        plan = types.SimpleNamespace(q0=np.asarray(q0, dtype=float), close=lambda: None)
        plan.why_not = lambda it, q: sg.TakeOutPlan.why_not(
            types.SimpleNamespace(key=sg._plan_key(item), q0=plan.q0), it, q
        )
        return plan

    @staticmethod
    def streams(q):
        """#142's push and raise as pre_grasp.wrist predicts them from joints q (stand-ins: 101
        and 102 points, 203 checked in all, as the robot's log has them), the same bits for the
        same q, as _HERE's follow."""
        q = np.asarray(q, dtype=float)
        push = q + np.outer(np.linspace(0.0, 1.0, 101), [0, 0.06, 0, -0.08, 0, 0.03, 0])
        lift = push[-1] + np.outer(np.linspace(0.0, 1.0, 102), [0, -0.02, 0, 0.03, 0, -0.01, 0])
        return push, lift

    def _outcome(self):
        self.calls += 1
        return self.outcomes.pop(0) if self.outcomes else "ok"

    def _push_close_raise(self, arm, ctx, push_s, close_s, raise_s, out, fail_why):
        T = arm.tool()
        TL.mark("grasp: push", "arm")
        arm.move_to(_ik_to(arm, T[:3, 3] + 0.08 * T[:3, 2]), push_s)
        if out == "fail":
            raise st.GrabFailed(fail_why)
        ctx.progress("grasp", 60.0, "closing the gripper")
        TL.mark("grasp: close", "arm")
        CLOCK.advance(close_s)
        arm.grip = 0.3
        if out == "miss":  # strategies/can.miss_check: closed past empty, reopened
            arm.grip = 0.85
            TL.mark("grasp: closed on nothing, reopen", "arm")
            CLOCK.advance(self.lat["can_reopen"].s)
            arm.grip = 0.0
            raise st.GrabFailed(
                f"{sg.MISSED}: the gripper closed to 0.850 on the can "
                "(grab_container_empty_grip 0.8), reopened; nothing lifted"
            )
        TL.mark("grasp: raise", "arm")
        arm.move_to(_ik_to(arm, arm.tool()[:3, 3] + [0.0, 0.0, 0.015]), raise_s)

    def grab_selected(self, item, *, front, cfg, arm, ctx, log, presolve=None, **_):
        L, out = self.lat, self._outcome()
        route = sg.route_of(item)
        if route == sg.CAN:
            phase("grasp: checks", L["can_checks"].s, "compute")
            q_now = np.asarray(arm.raw_joints(), dtype=float)
            if getattr(presolve, "here", False):
                q_pre = q_now  # presolve_here: the arm's own joints are the pre-grasp
                if not self.solved(item, q_now):  # presolve_ahead's, a Retry's
                    phase("grasp: push/raise IK follow", L["can_wrist_follow"].s * self.cpu,
                          "compute")  # fmt: skip
                    self.here.append((item.item_id, q_now))
            else:
                phase("grasp: pre-grasp IK (child)", 9.8, "compute")
                q_pre = q_now + np.radians([0, 2.0, 0, -2.0, 0, 1.0, 0])
            TL.mark("grasp: body check push+raise", "compute")
            for k, q in zip(("push", "raise"), self.streams(q_pre), strict=True):
                arm.check_path(q, f"grab: the {k} (predicted joints)", "stream")  # the guard's
            if out == "refuse":
                raise st.GrabRefused("the can is 7 cm from where the scan saw it (the last look)")
            if out == "unseen":
                raise st.GrabRefused("the can isn't seen where the scan saw it (the last look)")
            TL.mark("grasp: to the pre-grasp", "arm")
            if not arm.go_to_joint_config(q_pre, "approach: view -> pre-grasp"):  # #142's
                raise st.GrabRefused(f"approach: {arm.last_error}")
            self._push_close_raise(arm, ctx, L["can_push"].s, L["can_close"].s, L["can_raise"].s,
                                   out, "a force of 14 N on the gripper")  # fmt: skip
            return {"executed": True, "route": "hybrid"}
        if route == sg.TAKE_OUT:
            planned = _.get("planned")
            q_now = np.asarray(arm.raw_joints(), dtype=float)
            if planned is not None and not planned.why_not(item, q_now):
                TL.mark("grasp: the take-out planned during the move out", "compute")
            else:
                phase("grasp: take-out plan", L["takeout_plan"].s, "compute")
            if out == "refuse":
                raise st.GrabRefused("no take-out plan clears the shelf from here")
            go = GO_TO_SPEED_SCALE / float(cfg.get("curobo_speed_scale", GO_TO_SPEED_SCALE))
            phase("grasp: take-out approach", L["takeout_approach"].s * go, "arm")
            self._push_close_raise(
                arm,
                ctx,
                L["takeout_insert"].s,
                L["takeout_close"].s,
                L["takeout_lift"].s,
                out,
                "a force of 14 N on the gripper",
            )
            return {"executed": True, "lifted": True}
        raise AssertionError(f"no grasp fake for route {route}")

    def grab_cup(self, item, front, cfg, arm, ctx, log, execute, above, look, world=None,
                 libs=None, prep=None, urdf=None):  # fmt: skip
        """cup_grab.grab_cup's steps (CODE's cup_* say which of 12-09's cuts are in)."""
        L, out, o = self.lat, self._outcome(), self.opts
        phase("grasp: SAM 3 handle look", L["cup_look"].s, "perception")
        fingers_at = CLOCK.now() + L["cup_fingers"].s if o["cup_fingers_early"] else None
        phase("grasp: handle find", L["cup_handle"].s, "perception")
        if out == "refuse":
            raise st.GrabRefused("turn the cup so its handle faces the arm, then Retry")
        before = L["cup_plan"].s - L["cup_curobo_2"].s - 2 * L["cup_shape"].s  # setup + 28 IK
        leg = o["cup_leg"]
        if o["cup_prep"]:  # the search ran on the nominal handle while the arm moved
            if self.prep_done_at is not None and self.prep_done_at > CLOCK.now():
                phase("grasp: the nominal handle's search (the rest)",
                      self.prep_done_at - CLOCK.now(), "compute")  # fmt: skip
            setup = before * (1.0 - L["cup_ik_share"].s)
            ik = before * L["cup_ik_share"].s * 3.0 / 28.0  # the arm's + the two shapes'
            phase("grasp: arm shape from the nominal's seeds", setup + ik + L["cup_shape"].s,
                  "compute")  # fmt: skip
        else:
            phase("grasp: IK, arm shapes", before + 2 * L["cup_shape"].s, "compute")
        if not leg:
            phase("grasp: cuRobo to the pre", L["cup_curobo_2"].s, "compute")
        phase("grasp: body check previews", L["cup_preview"].s, "compute")
        if fingers_at is None:
            phase("grasp: the fingers close", L["cup_fingers"].s, "arm")
        elif fingers_at > CLOCK.now():
            phase("grasp: the fingers close (the rest)", fingers_at - CLOCK.now(), "arm")
        if leg:
            phase("grasp: to the measured pre (a joint line)",
                  self.line_s(L["cup_leg_m"].s, 0.10) + L["exec_overhead"].s, "arm")  # fmt: skip
        else:
            go = GO_TO_SPEED_SCALE / float(cfg.get("curobo_speed_scale", GO_TO_SPEED_SCALE))
            phase("grasp: to the measured pre (cuRobo)", L["cup_pre_move"].s * go, "arm")
        settle, over = L["line_settle"].s, L["exec_overhead"].s
        insert = sum(self.line_s(L[f"cup_{k}_m"].s, L[f"cup_{k}_mps"].s) + over + settle
                     for k in ("fast", "slow"))  # fmt: skip
        lift = self.line_s(L["cup_lift_m"].s, L["cup_lift_mps"].s) + over + settle
        self._push_close_raise(arm, ctx, insert, L["cup_lock"].s, lift + L["cup_held_read"].s,
                               out, "the fingers did not lock in the cup's handle")  # fmt: skip
        return {"executed": True, "route": "drinking"}

    def line_s(self, L_m, mps):
        """A straight line's seconds: cup_grab.cruise_plan's (CODE cup_cruise) or the minimum-jerk
        profile peaking at mps it replaced (take_out.straight_plan's)."""
        from fridge_peering_mode import cup_grab as cg

        if not self.opts["cup_cruise"]:
            return 1.875 * L_m / mps
        a = max(1.642 * mps * mps / L_m, cg.LINE_ACCEL_MPS2)
        v = min(mps, math.sqrt(a * L_m))
        return L_m / v + v / a

    def ik_s(self):
        return MAC_IK_CALL_S * self.cpu


class GraspGeometry:
    """#142's grasp module as the strategies use it: can_targets, HYBRID_STANDOFFS_M and
    grasp_orientation (grab_container e3ad20f, the robot's; this repo's grab_container has no
    can grab yet). test_flow_timing checks it against #142 where #142 imports."""

    STANDOFF_M = 0.10
    HYBRID_STANDOFFS_M = (0.08, 0.06, 0.04)
    APPROACH_TILT_DEG = 80.0
    FINGER_ROLL_DEG = 90.0
    CAN_FINGER_ROLL_DEG = 0.0
    CAN_DEPTH_M = 0.061
    CAN_LATERAL_M = -0.021
    RAISE_M = 0.06

    def grasp_orientation(self, yaw_deg, roll_deg=None):
        roll_deg = self.FINGER_ROLL_DEG if roll_deg is None else roll_deg
        yaw, tilt, roll = np.radians([yaw_deg, self.APPROACH_TILT_DEG, roll_deg])
        a = np.array([np.sin(tilt) * np.cos(yaw), np.sin(tilt) * np.sin(yaw), -np.cos(tilt)])
        a /= np.linalg.norm(a)
        up = np.array([0.0, 0.0, 1.0])
        s0 = up - np.dot(up, a) * a
        s0 /= np.linalg.norm(s0)
        s = np.cos(roll) * s0 + np.sin(roll) * np.cross(a, s0)
        s /= np.linalg.norm(s)
        return np.column_stack([np.cross(s, a), s, a])

    def can_targets(self, centre, yaw_deg):
        R = self.grasp_orientation(yaw_deg, self.CAN_FINGER_ROLL_DEG)
        a_h = np.array([R[0, 2], R[1, 2], 0.0]) / np.linalg.norm(R[:2, 2])
        left = np.array([-a_h[1], a_h[0], 0.0])
        p = np.asarray(centre, dtype=float) + self.CAN_DEPTH_M * R[:, 2] + self.CAN_LATERAL_M * left
        return p - self.STANDOFF_M * R[:, 2], p, p + np.array([0.0, 0.0, self.RAISE_M]), R


def _cup_libs():
    """cup.CupStrategy's stand-ins: drinking's grasp_poses (its SITE offsets) and the two
    exceptions it catches."""
    from fridge_peering_mode import cup_grab as cg

    def grasp_poses(h):
        R = np.asarray(h.R) @ np.array([[0, 1.0, 0], [0, 0, -1.0], [-1.0, 0, 0]]).T
        keys = ("pre", "inside_bottom", "inside_top", "lifted")
        return {k: (h.p + h.R @ np.asarray(cg.SITE[f"drinking.grasp.{k}_m"]), R) for k in keys}

    err = type("Refused", (Exception,), {})
    return types.SimpleNamespace(
        handle=types.SimpleNamespace(grasp_poses=grasp_poses),
        pm=types.SimpleNamespace(Refused=err), cw=types.SimpleNamespace(InvalidGeometry=err),
    )  # fmt: skip


def _container_libs(geom):
    from fridge_peering_mode.strategies import container as sc

    VIEW = {"VIEW_BACK_M": 0.3, "VIEW_UP_M": 0.15}

    def view_pose(c, R_grasp, tool_T_cam):  # grab_container scene.view_pose, the camera at the tool
        from scipy.spatial.transform import Rotation

        approach = R_grasp[:, 2]
        back = np.array([approach[0], approach[1], 0.0])
        back /= np.linalg.norm(back)
        p_cam = np.asarray(c) - scene.VIEW_BACK_M * back + np.array([0.0, 0.0, scene.VIEW_UP_M])
        z = np.asarray(c) - p_cam
        z /= np.linalg.norm(z)
        x = np.cross(z, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        R_cam = np.column_stack([x, np.cross(z, x), z])
        rolls = [
            R_cam @ Rotation.from_euler("z", s * 90, degrees=True).as_matrix() for s in (1, -1)
        ]
        R = min(rolls, key=lambda R: Rotation.from_matrix(R_grasp.T @ R).magnitude())
        return p_cam, Rotation.from_matrix(R).as_quat()

    scene = types.SimpleNamespace(view_pose=view_pose, **VIEW)
    del sc
    return geom, scene, None


class Probe:
    """grab_container's detect_brim client with no detect_brim: its server wait, then NoDetector."""

    def __init__(self, lat):
        self.lat, self.down = lat, ""

    def warm(self):
        """GrabContainerBrim.warm: the server waited for in the warm thread, not up."""
        CLOCK.advance(self.lat["detect_probe"].s)
        self.down = "grab_container's node is not up"

    def detect(self, yaw_deg, checkpoint, log):
        from fridge_peering_mode.strategies import container as sc

        if self.down:
            raise sc.NoDetector(self.down)
        phase("grasp: detect_brim probe", self.lat["detect_probe"].s, "wait")
        raise sc.NoDetector("grab_container's node has no detect_brim")


# ------------------------------------------------------------------ the scene and the run


def load_scene():
    d = json.loads(SCENE.read_text())
    f = d["front"]
    front = {k: (np.asarray(v, dtype=float) if isinstance(v, list) else v) for k, v in f.items()}
    items = [
        Item(i["item_id"], i["cls"], i["score"], tuple(i["center"]), tuple(i["size"]),
             i["depth"], i["lateral"], i["height"], i["bottom"], tuple(i["box"]), i["stamp_ns"])
        for i in d["items"]
    ]  # fmt: skip
    return front, items, d["cfg"]


def node_params():
    return test_lookat_params()


def test_lookat_params():
    import ast

    tree = ast.parse((CAP / "fridge_peering_mode" / "node.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", None) == "PARAMS")  # fmt: skip
    return ast.literal_eval(node.value)


@dataclass
class Scenario:
    name: str
    target: str  # item id
    handle: bool = False  # mark the target the drinking cup (the blue handle)
    outcomes: tuple = ()  # Grasps' per call
    choices: tuple = ()  # at each hold
    select_s: float = 5.0  # log: first row to Grab, median 5.0 s
    choice_s: float = 2.0
    lookat_kept: bool = False  # the session's look-at done before: its plan kept (lookat_cache)
    # what each recovery look (grab_recovery.look_items) sees where the item should be: "same"
    # (it, where the scan saw it), "moved" (one of its class 7 cm to the left), "two" (two of its
    # class, 7 cm left and 6 cm right), "none"; () no wrist camera (no look)
    looks: tuple = ()
    view: bool = False  # a better view checked (assumed at view_joint_deg when the scene has none)


SCENARIOS = (
    Scenario("can", "can_1"),
    Scenario("cup (blue handle)", "cup_3", handle=True),
    Scenario("container (take-out)", "food_container_1"),
    # refused: the recovery's look sees nothing, no better view passes (the scene's): the hold
    Scenario(
        "can: refused, Retry", "can_1", outcomes=("refuse",), choices=(sv.RETRY,), looks=("none",)
    ),  # fmt: skip
    Scenario(
        "can: refused, Adjust", "can_1", outcomes=("refuse",), choices=(sv.ADJUST,), looks=("none",)
    ),  # fmt: skip
    Scenario(
        "can: refused, Back out, Grab",
        "can_1",
        outcomes=("refuse",),
        choices=(sv.BACK_OUT,),
        looks=("none",),
    ),  # fmt: skip
    Scenario(
        "can: failed after the push, Retry", "can_1", outcomes=("fail",), choices=(sv.RETRY,)
    ),  # fmt: skip
    Scenario("can, the node's next run (look-at kept)", "can_1", lookat_kept=True),
    # the automatic recoveries (recovery.py's branches), no choice by the user but the pick
    Scenario(
        "recovery: can 7 cm off, auto-retarget", "can_1", outcomes=("refuse",), looks=("moved",)
    ),  # fmt: skip
    Scenario(
        "recovery: can not seen, better view, grab",
        "can_1",
        outcomes=("unseen",),
        looks=("none", "same"),
        view=True,
    ),  # fmt: skip
    Scenario(
        "recovery: closed on nothing, re-grasp", "can_1", outcomes=("miss",), looks=("same",)
    ),  # fmt: skip
    Scenario(
        "recovery: two cans, pick on screen", "can_1", outcomes=("refuse",), looks=("two",)
    ),  # fmt: skip
    Scenario(
        "recovery: not seen from the view, Back out to the shelf view, Grab",
        "can_1",
        outcomes=("unseen",),
        looks=("none", "none"),
        view=True,
        choices=(sv.BACK_OUT,),
    ),  # fmt: skip
)


@contextlib.contextmanager
def _patched(clock, tl, grasps, mods):
    """time and threading of the flow's modules on the clock; the grasps' fakes in."""
    global CLOCK, TL
    import rammp_arm
    from fridge_peering_mode import cup_grab

    CLOCK, TL = clock, tl
    vt = types.SimpleNamespace(monotonic=clock.now, sleep=clock.sleep, time=_time.time,
                               strftime=_time.strftime, perf_counter=clock.now)  # fmt: skip
    saved = []

    def put(obj, name, value):
        saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    for m in mods:
        if hasattr(m, "time"):
            put(m, "time", vt)
    put(threading, "Thread", VThread)
    put(rammp_arm, "TOOL_Z", TOOL_Z)
    put(sg, "grab_selected", grasps.grab_selected)
    put(cup_grab, "grab_cup", grasps.grab_cup)
    put(failures, "FAIL_DIR", str(Path(_tmp()) / "fpm_fail"))
    try:
        yield
    finally:
        for obj, name, value in reversed(saved):
            setattr(obj, name, value)
        CLOCK = TL = None


def _tmp():
    import tempfile

    return tempfile.mkdtemp(prefix="flow_timing_")


def run(scn: Scenario, cpu: str = "pessimistic", opts=None, lat=None) -> dict:
    """One scenario: its timeline, total and machine time (s)."""
    from fridge_peering_mode.strategies import can as s_can
    from fridge_peering_mode.strategies import container as s_box
    from fridge_peering_mode.strategies import cup as s_cup

    opts = {**CODE, **WHAT_IF, **(opts or {})}
    L = {**LATENCY, **(lat or {})}
    scale = CPU_SCALE[cpu]
    clock, tl = Clock(), Timeline()
    front, items, scene_cfg = load_scene()
    if scn.handle:
        items = [replace(i, handle=True) if i.item_id == scn.target else i for i in items]
    cfg = {**test_lookat_params(), **scene_cfg, "approach_direct": True, "approach_chair": True}
    geom = GraspGeometry()
    grasps = Grasps(L, scale, scn.outcomes)
    grasps.opts = opts
    mods = [bf, pl, routes, s_cup, s_box, mg, gr]
    with _patched(clock, tl, grasps, mods), contextlib.ExitStack() as stack:
        put = stack.enter_context(contextlib.ExitStack())
        saved = []

        def patch(obj, name, value):
            saved.append((obj, name, getattr(obj, name)))
            setattr(obj, name, value)

        put.callback(lambda: [setattr(o, n, v) for o, n, v in reversed(saved)])
        patch(sg, "_libs", lambda: (geom, None, None, None))
        patch(sg, "tool_model", lambda urdf: CLOCK.work(L["can_warm"].s / 2))
        patch(sg, "_gripper", lambda urdf: CLOCK.work(L["can_warm"].s / 2))
        patch(sg, "presolve_here", _presolve_here)
        patch(sg, "presolve_ahead", grasps.presolve_ahead)
        if opts["takeout_ahead"]:
            patch(sg, "take_out_ahead", grasps.take_out_ahead)
        else:  # the take-out planned at the grasp (before reviewer-9)
            patch(sg, "take_out_ahead", lambda *a_, **k_: None)
        patch(bf, "SimCorridor", Corridor)
        write = failures.write
        patch(
            failures,
            "write",
            lambda *a_, **k_: (CLOCK.work(L["bundle_write"].s * scale), write(*a_, **k_))[1],
        )
        lv = lvl.Level(URDF, _T_tool())
        lv.chain.ik = costed(lv.chain.ik, MAC_IK_CALL_S * scale)
        home = np.asarray(cfg["home_joints_rad"], dtype=float)
        arm = Arm(lv, home, L)
        user = User(scn.target, L, scn.select_s, scn.choice_s, scn.choices)
        views = ScanViews(arm, lv, front, items, cfg, L, user, opts, kept=scn.lookat_kept)
        if opts.get("near_person_mps"):  # what-if: the move out's speed near the person
            patch(routes, "DIRECT_SPEED_MPS", float(opts["near_person_mps"]))
            patch(routes, "NEAR_ITEM_MPS", float(opts["near_person_mps"]))
            cfg["approach_route_fast_mps"] = max(
                float(cfg["approach_route_fast_mps"]), float(opts["near_person_mps"])
            )
        base = Base(L["chair_tau"].s)
        log = types.SimpleNamespace(lines=[])
        log.info = log.warning = log.error = lambda s: log.lines.append(s)
        a = bf.ApproachViews(views, user, cfg, base, lambda: "", log)

        def measure(q):
            n = len(bl.densify(np.atleast_2d(np.asarray(q, dtype=float))))
            CLOCK.work(n * L["body_check_per_pt"].s)
            return bl.PathCheck(True, "", 0.5, "", 0.5, "", n, 0.5, "", 0.0, 0.5)

        a.guard = mg.MoveGuard(
            log,
            measure=measure,
            forearm=a.forearm,
            forearm_goal_m=float(cfg["approach_forearm_goal_min_m"]),
        )
        views._arm = mg.GuardedArm(arm, a.guard, speed_scale=float(cfg["curobo_speed_scale"]))
        arm.label = lambda: views._arm._label
        a.recorder = lambda: Recorder(arm)
        p = a.pipeline
        made = {
            sg.CAN: s_can.CanStrategy(robot_description=arm.robot_description),
            sg.CUP: s_cup.CupStrategy(libs=_cup_libs()),
            sg.TAKE_OUT: s_box.ContainerStrategy(
                Probe(L), libs=_container_libs(geom), presolve=None
            ),  # fmt: skip
        }
        warm_cost = {sg.CAN: 0.0, sg.CUP: L["cup_warm"].s, sg.TAKE_OUT: 1.0}
        for route, s in made.items():
            s.warm = _costed_warm(s.warm, warm_cost[route])
        p._strategies = dict(made)
        cup = made[sg.CUP]
        prepare = cup._prepare

        def prepared(*a, **k):  # cup_grab.prepare's cost, on its thread: setup, 28 IK, 2 shapes
            prepare(*a, **k)
            CLOCK.work(L["cup_plan"].s - L["cup_curobo_2"].s)
            grasps.prep_done_at = CLOCK.now()

        cup._prepare = prepared
        _instrument(a, p, user, L)
        _code_off(p, opts)  # after the cache's clock: its schedule sees no pause
        _recovery(p, scn, next(i for i in items if i.item_id == scn.target), L, opts)
        if opts.get("contention"):  # SENSITIVITY: CPU costs x it while the cache and warm run
            k, busy = float(opts["contention"]), p.cache.busy_at
            clock.penalty = lambda t: k if busy(t) and clock.warm_at(t) else 1.0

        TL.mark("open: the arm home check", "node")
        clock.advance(L["home_check"].s)
        TL.mark("base SHARED", "node")
        clock.advance(L["base_shared"].s)
        TL.mark("front measure (SAM 3)", "perception")
        if opts["lookat_early"] and scn.lookat_kept:  # lookat_early: sent at the capture
            clock.advance(L["front_capture"].s)
            views.early_at = clock.now()
            clock.advance(L["front_measure"].s - L["front_capture"].s)
        else:
            clock.advance(L["front_measure"].s)
        out = sv.ShelfView(a, user, sv.Settings(redetect=False)).run()
        p.cache.draw()
        tl.end("main")
        for lane in list(tl._open):
            tl.end(lane)
    total = clock.t
    human = sum(t1 - t0 for t0, t1, _ in user.human)
    return {
        "scenario": scn.name, "cpu": cpu, "opts": opts, "ended": out.get("ended"),
        "why": out.get("why"), "total_s": round(total, 2), "human_s": round(human, 2),
        "machine_s": round(total - human, 2), "pipeline": out.get("grab", {}).get("pipeline"),
        "spans": [s.__dict__ for s in tl.spans], "human": user.human,
        "grasp_calls": grasps.calls, "log": log.lines,
        "carry": next((ln.split("; carry: ", 1)[1] for ln in log.lines if "; carry: " in ln), ""),
    }  # fmt: skip


def _recovery(p, scn, target, L, scn_opts=None):
    """grab_recovery's wrist look (look_items: a scan's SAM 3 detect, seeing scn.looks one by
    one) and, scn.view, a better view at view_joint_deg when the scene's own views (planned for
    real, in their thread) have none that passes."""
    from fridge_peering_mode import grab_recovery as gr
    from fridge_peering_mode import twitch as tw
    from fridge_peering_mode.obstacles import front_axes

    scn_opts = scn_opts or {}
    if scn.looks:
        looks = list(scn.looks)
        offsets = {"same": (0.0,), "moved": (0.07,), "two": (0.07, -0.06), "none": ()}

        def look(front):
            extra = float(scn_opts.get("recovery_look_extra_s") or 0.0)
            phase("recovery: wrist look (SAM 3)", L["sam3_detect"].s + extra, "perception")
            what = looks.pop(0) if looks else "none"
            scan = getattr(p, "_scan_front", None) or front
            d = np.asarray(front["origin"], dtype=float) - np.asarray(scan["origin"], dtype=float)
            c = np.asarray(target.center, dtype=float) + d
            side = front_axes(front)[1]
            return [replace(target, item_id=f"seen_{k}", center=tuple(c + o * side))
                    for k, o in enumerate(offsets[what])], ""  # fmt: skip

        p.looker = look
    if not scn.view:
        return
    plan_views = p._plan_views

    def planned(item, front, env, q_pre):
        got, why = plan_views(item, front, env, q_pre)
        if got is not None:
            return got, why
        q_pre = np.asarray(q_pre, dtype=float)
        turn = math.radians(L["view_joint_deg"].s)
        q_view = q_pre + np.array([0, 0, 0, 0, 0, turn, 0])  # the wrist tilted: the largest turn
        dur = max(gr.VIEW_MIN_S, turn / gr.VIEW_JOINT_SPEED_RAD_S)
        paths = []
        for q0, q1 in ((q_pre, q_view), (q_view, q_pre)):
            pts = tw.min_jerk(q0, q1, dur)
            paths.append(bf.JointPath(True, "", *(np.array([x[j] for x in pts]) for j in range(3))))
            p.a.guard.measure(paths[-1].q, remember=True)
        view = types.SimpleNamespace(name="back (assumed)")
        return gr._ViewPlan(item.item_id, view, paths[0], paths[1], q_view), ""

    p._plan_views = planned


def sensitivity(cpu: str = "pessimistic", scenarios=None) -> dict:
    """{scenario: {row: machine s}} for SENSITIVITY's rows, the nominal ("nominal") and all of
    them together ("worst case")."""
    rows = dict(SENSITIVITY)
    rows["worst case"] = (
        {k: v for o, _ in SENSITIVITY.values() for k, v in o.items()},
        {k: v for _, la in SENSITIVITY.values() for k, v in la.items()},
    )
    out = {}
    for scn in scenarios or SCENARIOS:
        got = {"nominal": run(scn, cpu)["machine_s"]}
        for name, (opts, lat) in rows.items():
            lat = {k: Lat(v, "assumed", f"sensitivity: {name}") for k, v in lat.items()}
            got[name] = run(scn, cpu, opts=opts, lat=lat)["machine_s"]
        out[scn.name] = got
    return out


def sensitivity_table(sens) -> str:
    cols = list(next(iter(sens.values())))
    w = max(len(n) for n in sens)
    head = f"{'':{w}s}  " + "  ".join(f"{c[:14]:>14s}" for c in cols)
    lines = [head]
    for name, got in sens.items():
        lines.append(f"{name:{w}s}  " + "  ".join(
            f"{got[c]:>13.1f}{'!' if got[c] > BUDGET_S else ' '}" for c in cols))  # fmt: skip
    return "\n".join(lines) + f"\n(! over the {BUDGET_S:.0f} s budget)"


def _T_tool():
    T = np.eye(4)
    T[2, 3] = TOOL_Z
    return T


def _presolve_here():
    run = lambda *a, **k: ([], 0.0)  # noqa: E731 -- the fake grasp times its own follow
    run.here = True
    return run


def _costed_warm(warm, s):
    def call(*a, **k):
        out = warm(*a, **k)
        CLOCK.work(s)
        return out

    return call


def _instrument(a, p, user, L):
    """Phase marks on the main lane at the flow's steps, and the user's stick modes."""

    def wrap(obj, name, before=None, after=None):
        fn = getattr(obj, name)

        def call(*args, **kw):
            if before:
                before(*args, **kw)
            try:
                return fn(*args, **kw)
            finally:
                if after:
                    after(*args, **kw)

        setattr(obj, name, call)

    wrap(p, "run", before=lambda *a_, **k: TL.mark("press: the move out sent", "compute"))
    wrap(a, "_settle", before=lambda *a, **k: TL.mark("settle", "arm"),
         after=lambda *a, **k: TL.mark("warm: joined", "wait"))  # fmt: skip

    def mode(m, name, cat):
        def set_(*_a, **_k):
            user.set_mode(m)
            if name:
                TL.mark(name, cat)

        return set_

    wrap(a, "drive_in", before=mode("drive", "chair: drive-in (user)", "chair"),
         after=mode("", None, None))  # fmt: skip
    wrap(a, "_wheels_back", before=mode("back", "chair: back-off (user)", "chair"),
         after=mode("", "carry: plan wait", "wait"))  # fmt: skip
    wrap(a, "_carry", before=mode("", "carry", "arm"))
    wrap(p, "_back", before=lambda *a_, **k: TL.mark("back out along the route", "arm"))
    wrap(a, "home", before=lambda: TL.mark("home", "arm"))
    wrap(p.cache, "get", before=lambda item: TL.mark("press: route cache", "wait"))
    # the refusal's reason and bundle, and the recovery's steps (grab_recovery.py; its moves are
    # marked by their own labels)
    wrap(p, "_refuse", before=lambda *a_, **k: TL.mark("refused: reason + bundle", "compute"))
    wrap(p, "_look", after=lambda *a_, **k: TL.mark("recovery: decide", "compute"))
    wrap(a, "_grab_stopped", before=lambda *a_, **k: TL.mark("the stopped grab reversed", "arm"))
    for name in ("grasp",):
        for s in p._strategies.values():
            wrap(s, name, before=lambda *a_, **k: TL.mark("grasp", "compute"))
    _cache_clock(p)


def _code_off(p, opts):
    """The reviewer-9 cuts CODE turns off, as the code was before them."""
    if not opts["cache_pause"]:
        p.cache.pause = p.cache.resume = lambda: None
    if not opts["bundle_thread"]:  # the bundle written before the refusal returns
        refuse = p._refuse

        def refused(*a, **k):
            out = refuse(*a, **k)
            th = getattr(p, "_bundle_thread", None)
            if th is not None:
                th.join()
            return out

        p._refuse = refused


def _cache_clock(p):
    """The route cache as it runs on the robot: its thread computes the items one by one from
    prepare (each its own compute's cost), the next one the queue's head when the last ends, the
    highlighted item moved to the head at every change (RouteCache.prefer); a press waits for the
    item's route if the thread is on it, else computes it itself (RouteCache.get). The thread runs
    to its end at start (VThread): each item's cost is kept, and the order replayed against the
    prefer calls as they come; paused from the press to the grab's end (RouteCache.pause: the item
    it is on given up, back at the queue's head)."""
    cache = p.cache
    cost, order, t_start, prefs = {}, [], [], []  # item_id -> s; the start order; (t, item_id)
    pauses = []  # [t0, t1]: RouteCache.pause .. resume (t1 inf until resumed)
    pause, resume = cache.pause, cache.resume

    def pause_():
        if not pauses or pauses[-1][1] < math.inf:
            pauses.append([CLOCK.now(), math.inf])
        return pause()

    def resume_():
        if pauses and pauses[-1][1] == math.inf:
            pauses[-1][1] = CLOCK.now()
        return resume()

    cache.pause, cache.resume = pause_, resume_
    compute = cache._compute

    def timed(item, *a, **k):
        t0 = CLOCK.now()
        try:
            return compute(item, *a, **k)
        finally:
            if CLOCK.lane[-1] == "route_cache":
                cost[item.item_id] = CLOCK.now() - t0
                if not order:
                    t_start.append(t0)
                order.append(item.item_id)

    cache._compute = timed
    prefer = cache.prefer

    def prefer_(item):
        if item is not None and (not prefs or prefs[-1][1] != item.item_id):
            prefs.append((CLOCK.now(), item.item_id))
        return prefer(item)

    cache.prefer = prefer_

    def schedule(upto, spans=None):
        """{item_id: (t0, t1)} as the thread ran them, the prefer calls up to `upto` applied as
        RouteCache does: the item to the queue's head and, when the thread is on another, that one
        given up (its work lost) and put back after it. `spans`: every compute, given up or not."""
        queue, out = list(order), {}
        t = t_start[0] if t_start else 0.0
        events = sorted(e for e in prefs if e[0] <= upto)
        stops = [(t0, t1) for t0, t1 in pauses if t0 <= upto]
        while queue:
            held = next((t1 for t0, t1 in stops if t0 <= t < t1), None)
            if held is not None:  # paused: nothing started until resumed
                if held == math.inf:
                    break
                t = held
                continue
            for _, iid in [e for e in events if e[0] <= t]:
                if iid in queue:
                    queue.insert(0, queue.pop(queue.index(iid)))
            events = [e for e in events if e[0] > t]
            iid = queue.pop(0)
            end = t + cost[iid]
            stop = next((t0 for t0, _ in stops if t < t0 < end), None)
            if stop is not None:  # paused: given up, back at the head
                if spans is not None:
                    spans.append((iid + " (paused)", t, stop))
                queue.insert(0, iid)
                t = stop
                continue
            cut = next((e for e in events if e[0] < end and e[1] != iid and e[1] in queue), None)
            if cut is not None:  # given up for the highlighted item
                if spans is not None:
                    spans.append((iid + " (given up)", t, cut[0]))
                queue.insert(0, iid)
                t = cut[0]
                continue
            out[iid] = (t, end)
            if spans is not None:
                spans.append((iid, t, end))
            t = end
        return out

    def draw():
        spans = []
        schedule(math.inf, spans)
        for iid, t0, t1 in spans:
            TL.span("route_cache", f"route {iid}", t0, t1, "compute")

    cache.draw = draw

    def busy_at(t):
        """The thread computing an item at t (as its schedule runs up to t)."""
        return any(t0 <= t < t1 for t0, t1 in schedule(t).values())

    cache.busy_at = busy_at
    get = cache.get

    def get_(item):
        now = CLOCK.now()
        if item.item_id not in cache._routes or item.item_id in order:
            prefer_(item)  # RouteCache.get's: the thread off any other item
        t = schedule(now).get(item.item_id)
        route = cache._routes.get(item.item_id)
        if t is None or route is None:
            return get(item)
        t0, t1 = t
        if t1 <= now:
            return route, "cached"
        if t0 <= now:
            CLOCK.advance(t1 - now)
            return route, "waited for"
        CLOCK.advance(t1 - t0)
        return route, "planned at the press"

    cache.get = get_


# ------------------------------------------------------------------ reports


def phases(res, lane="main") -> list:
    """[(name, seconds, cat)] summed by name, in first-seen order."""
    out = {}
    for s in res["spans"]:
        if s["lane"] != lane:
            continue
        k = s["name"]
        got = out.setdefault(k, [0.0, s["cat"]])
        got[0] += s["t1"] - s["t0"]
    return [(k, round(v[0], 2), v[1]) for k, v in out.items()]


def table(res) -> str:
    rows = [
        f"{res['scenario']}: machine {res['machine_s']:.1f} s "
        f"(total {res['total_s']:.1f}, human {res['human_s']:.1f}), {res['ended']}"
    ]
    for name, s, cat in phases(res):
        rows.append(f"  {s:6.2f}  {cat:10s} {name}")
    if res.get("carry"):
        rows.append(f"  carry's limits: {res['carry']}")
    return "\n".join(rows)


# the 12-09 reviewer's nominal-can budget (review/reviewer-3.md (c)): (phase, target s, the main
# lane's phases it sums, by their names' start)
REVIEW_PHASES = (
    ("Base SHARED + scene capture", 0.8, ("base SHARED", "front measure")),
    ("Look-at move || scene SAM 3", 1.8, ("look-at:",)),
    ("Settle + wrist SAM 3 + items", 2.5, ("scan:",)),
    ("Pan twitch", 0.0, ("pan twitch",)),
    ("Grab press -> motion", 0.1, ("press:",)),
    ("Guided route || warm", 7.5, ("grab: the move out", "settle")),
    ("Grasp", 5.5, ("grasp:",)),
    ("Back-out || early carry search", 3.5, ("chair: back-off",)),
    ("Carry home + release", 4.2, ("carry",)),
)


def review_phases(res) -> dict:
    """{reviewer phase: seconds} for a run (REVIEW_PHASES), and "other" for the rest of its
    machine time (recovery moves, home)."""
    out = {name: 0.0 for name, _, _ in REVIEW_PHASES}
    out["other"] = 0.0
    for name, sec, cat in phases(res):
        if cat == "human":
            continue
        key = next((n for n, _, pre in REVIEW_PHASES if name.startswith(pre)), "other")
        out[key] += sec
    return {k: round(v, 2) for k, v in out.items()}


def top(res, n=3) -> list:
    got = [p for p in phases(res) if p[2] != "human"]
    return sorted(got, key=lambda p: -p[1])[:n]


def gantt(results, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = Path.home() / "code-stuff/alex-style-guide/matplotlib"  # alex_style, when there
    style = Path(os.environ.get("FLOW_TIMING_STYLE", style))
    ax_style = None
    if style.exists():
        sys.path.insert(0, str(style))
        import alex_style as ax_style

        pal = ax_style.use("dark")
        colors = pal["series"]
        muted = pal["muted"]
    else:
        colors = ["#2f62e8", "#e03a2f", "#0f9a66", "#a45ee0", "#1a9cc0", "#d9539a"]
        muted = "#8a877e"
    cat_color = {
        "node": colors[4],
        "perception": colors[3],
        "compute": colors[1],
        "arm": colors[0],
        "chair": colors[2],
        "wait": colors[5],
        "human": muted,
    }
    fig, a = plt.subplots(figsize=(13, 0.55 * len(results) + 1.6))
    for k, res in enumerate(results):
        y = len(results) - 1 - k
        human = [(t0, t1) for t0, t1, _ in res["human"]]

        def machine(t, human=human):  # the time less the user's decisions before it
            return t - sum(max(0.0, min(t, t1) - t0) for t0, t1 in human)

        for s in res["spans"]:
            if s["lane"] != "main" or s["cat"] == "human":
                continue
            t0, t1 = machine(s["t0"]), machine(s["t1"])
            a.barh(y, t1 - t0, left=t0, height=0.6, color=cat_color.get(s["cat"], muted),
                   linewidth=0)  # fmt: skip
        a.text(res["machine_s"] + 0.5, y, f"{res['machine_s']:.0f} s", va="center",
               fontsize=8, fontfamily="Roboto Mono", color=muted)  # fmt: skip
    a.set_yticks(range(len(results)))
    a.set_yticklabels([r["scenario"] for r in reversed(results)], fontsize=8)
    a.axvline(BUDGET_S, color="#e6c229", linestyle=(0, (4, 3)), linewidth=1.2)
    a.text(BUDGET_S, len(results) - 0.4, "60 s budget", fontsize=7.5, color="#e6c229")
    a.set_xlabel("Machine time from opening the shelf view (the user's decisions left out), s")
    a.set_ylabel("Scenario")
    a.grid(axis="x", linestyle=(0, (2, 4)))
    cats = [c for c in CATS if c != "human"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=cat_color[c]) for c in cats]
    a.legend(handles, cats, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=len(CATS),
             frameon=False, fontsize=8)  # fmt: skip
    if ax_style is not None:
        ax_style.title(
            a,
            "Shelf-view grab: timeline per scenario",
            "Virtual clock, Jetson-under-load CPU costs (x31); the user's choices left out",
        )
        fig.tight_layout()
        ax_style.save(fig, str(path))
    else:
        fig.tight_layout()
        fig.savefig(str(path), dpi=150)
    plt.close(fig)


def main(argv) -> int:
    out = Path(argv[1]) if len(argv) > 1 else Path(".")
    out.mkdir(parents=True, exist_ok=True)
    cpu = argv[2] if len(argv) > 2 else "pessimistic"
    results = [run(s, cpu) for s in SCENARIOS]
    for r in results:
        print(table(r))
        print()
    print(f"latencies (CPU costs x {CPU_SCALE[cpu]:g}, the Jetson under load):")
    for name, lat in LATENCY.items():
        print(f"  {name:20s} {lat.s:7.4f} s  {lat.kind:9s} {lat.source}")
    print("\nmachine s: " + ", ".join(f"{r['scenario']} {r['machine_s']:.1f}" for r in results))
    sens = sensitivity(cpu)
    print("\nsensitivity (machine s; reported, not a budget):")
    print(sensitivity_table(sens))
    (out / "flow_timing.json").write_text(
        json.dumps(
            {
                "latency": {k: vars(v) for k, v in LATENCY.items()},
                "runs": [{k: v for k, v in r.items() if k != "log"} for r in results],
                "sensitivity": sens,
            },
            indent=1,
            default=str,
        )
    )
    gantt(results, out / "flow_timing.png")
    print(f"wrote {out / 'flow_timing.png'}")
    return 0 if all(r["machine_s"] <= BUDGET_S for r in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
