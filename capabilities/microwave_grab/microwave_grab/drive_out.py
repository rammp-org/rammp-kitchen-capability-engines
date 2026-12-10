"""The take-out's drive-out: after the lift off the glass the user backs the chair out with the joystick while the
arm holds the container still; once the container is `drive_out_clear_m` outside the microwave's mouth the arm
carries it back to where the action started, while the user keeps driving.

After fridge_peering_mode's "wheels first" retreat (PR #153, base_follow.retreat / _wheels_back / _carry):
stick_twist and MIB_PROFILES are copied from its approach.py. The chair is driven through the engine's own
`self.base` (SHARED, granted by the orchestrator for "base" in required_resources), not that branch's SharedBase,
which calls /base/acquire_control itself.

  BACK     the arm holds its joints (the driver holds them: nothing is streamed) and rides with the chair. The
           stick's pull back drives the chair backward exactly as in ENABLED (stick_twist on the MIB's active
           profile: the same speed for the same stick, no cap, the MIB's own acceleration). Its turn and its push
           forward are ignored: the container is in or at the oven, a turn swings it into the walls or the open
           door and forward pushes it back in.
  RETRACT  from the tick the held container and the fingertips are clear_m outside the mouth, without stopping the
           chair: the arm's return runs in a thread (the node's: planned, checked against the user's body, then
           one joint trajectory). The stick still only backs the chair: the arm is still out in front, beside the
           open door.
  DRIVE    the arm's move has ended at its goal: the stick drives the chair exactly as in ENABLED (forward, back,
           turning). The arm's move ended short of its goal: still back only.
  DONE     the arm's move has ended and the stick has been centred CENTRED_S: the node hands driving back
           (ENABLED: the joystick drives the chair itself again).

How far out the container is (HeldItem, Travel). The microwave's mouth (the opening's frame plane: a point b0 on
it and its inward normal n, arm_mount) is measured by the scene camera before the grasp, with the chair still. The
held container is a rigid set of points in the tool frame from the grasp: its front brim point (the wrist camera's),
its far edge one brim diameter further along the line in (collision_world.minimum_withdrawal's model), and the
fingertips. Their depth past the mouth is FK of the arm's measured joints against that mouth, every tick. While
the arm holds, only the chair moves, and the chair only reverses (no turn), so the container leaves the oven by the
chair's backward travel along its own forward axis (arm_mount x) times n's x. That travel is the smaller of two
estimates: the odometry's forward speed integrated (its body-frame twist, never its pose: the pose carries the
odometry's heading, which drifts and shows turns that never happened) and the commanded twists run through the
MIB's acceleration limit. The smaller one fires the trigger later, never earlier, and the two must agree within
disagree_m or the chair is stopped (wheels slipping or the chair blocked, odometry lost, the MIB not driving on the
twists): the arm then holds and the run ends.

Pure: no ROS imports. The node gives it the base, the joystick, FK and the arm's return (run()).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

import numpy as np

# RAMMP-mib-fw 53fe07b MIBconfig.hpp drive_profile_{low,normal,high}: (forward m/s, reverse m/s, turn rad/s) at full
# stick. In SHARED the MIB divides a twist by these same maxima and drives the planner it drives the stick with in
# ENABLED, so a twist of stick_twist() is the stick's ENABLED drive (fridge_peering_mode approach.py, PR #153).
MIB_PROFILES = {0: (0.35, 0.35, 1.0), 1: (0.75, 0.4, 1.0), 2: (1.0, 1.0, 3.14159)}
RATE_HZ = 20.0  # the loop: one twist per pass (the MIB stops 300 ms after the last)
LAPSE_S = 0.3  # the MIB stops this long after the last twist
CENTRED_MAX = 0.1  # the stick within this of the middle: centred
CENTRED_S = 0.5  # centred this long, the arm's move over: driving handed back
JOIN_S = 0.2  # a failure: how long run() waits for the arm's thread before the engine cancels its move

BACK, RETRACT, DRIVE, DONE = "back", "retract", "drive", "done"
HELD = "held"  # the arm's move ended short of its goal: back only until the stick is centred


class Stopped(Exception):
    """The drive-out stopped the chair and the arm holds: why in the message."""


def stick_twist(x, y, profile):
    """(linear m/s, angular rad/s) for the stick (x right, y forward, each in [-1, 1]) as the MIB drives it in
    ENABLED on `profile` (MibStatus.active_profile; unknown: LOW). Copied from fridge_peering_mode (PR #153)."""
    fwd, rev, turn = MIB_PROFILES.get(profile, MIB_PROFILES[0])
    x = min(max(float(x), -1.0), 1.0)
    y = min(max(float(y), -1.0), 1.0)
    return y * (fwd if y >= 0.0 else rev), -x * turn


class HeldItem:
    """The held container and the fingertips as points fixed in the tool frame from the grasp, and the mouth.

    `T_grasp`: the tool frame at the grasp (FK of the measured joints, arm_mount); `brim`: the container's front
    brim point the wrist camera found; `heading`: the line in (level); `diameter`: the container's (its far edge is
    this far past the brim point along the line in); `tip`: the fingertips in the tool frame; `b0`, `n`: a point on
    the mouth's plane and its inward normal (arm_mount)."""

    def __init__(self, T_grasp, brim, heading, diameter, tip, b0, n):
        T = np.asarray(T_grasp, dtype=float)
        h = np.asarray(heading, dtype=float)
        brim = np.asarray(brim, dtype=float)
        world = np.array([brim, brim + float(diameter) * h])
        inv = np.linalg.inv(T)
        local = (inv[:3, :3] @ world.T).T + inv[:3, 3]
        self.points = np.vstack([local, np.asarray(tip, dtype=float)])  # in the tool frame
        self.b0 = np.asarray(b0, dtype=float)
        self.n = np.asarray(n, dtype=float) / np.linalg.norm(n)

    def depth(self, T_tool):
        """How far (m, + into the oven) the deepest of the points is past the mouth, the tool frame at T_tool."""
        T = np.asarray(T_tool, dtype=float)
        world = (T[:3, :3] @ self.points.T).T + T[:3, 3]
        return float(np.max((world - self.b0) @ self.n))


class Travel:
    """The chair's backward travel along its forward axis since the drive-out began (m, + backed), two ways: the
    odometry's body-frame forward speed integrated, and the commanded twists through the MIB's acceleration
    (`accel`, m/s^2) and its LAPSE_S stop. back() is the smaller."""

    def __init__(self, accel):
        self.accel = float(accel)
        self.odom = 0.0  # m along forward (+ forward)
        self.model = 0.0
        self._odom_at = None  # (t, vx) of the last odometry
        self._cmd_at = None  # t of the last command
        self._cmd = 0.0
        self._v = 0.0  # the model's speed
        self._model_t = None

    def odometry(self, t, vx):
        if self._odom_at is not None:
            t0, v0 = self._odom_at
            self.odom += 0.5 * (v0 + float(vx)) * max(0.0, t - t0)
        self._odom_at = (t, float(vx))

    def _advance(self, t):
        if self._model_t is None:
            self._model_t = t
            return
        dt = max(0.0, t - self._model_t)
        target = self._cmd if self._cmd_at is not None and t - self._cmd_at <= LAPSE_S else 0.0
        step = self.accel * dt
        v1 = self._v + max(-step, min(step, target - self._v))
        self.model += 0.5 * (self._v + v1) * dt
        self._v, self._model_t = v1, t

    def command(self, t, v):
        self._advance(t)
        self._cmd, self._cmd_at = float(v), t

    def back(self, t=None):
        if t is not None:
            self._advance(t)
        return min(-self.odom, -self.model)

    def disagreement(self):
        return abs(self.odom - self.model)


@dataclass
class Step:
    v: float  # the twist to send: forward m/s
    w: float  # turn rad/s
    phase: str
    start_retract: bool = False  # this tick: start the arm's return
    out_m: float = 0.0  # how far the container is outside the mouth (m, + out); BACK only
    frac: float = 0.0  # of the way to the trigger


class Logic:
    """The phases (module doc), one tick at a time; no I/O. `clear_m`: the trigger's distance outside the mouth;
    `fwd_n`: the chair's forward axis . the mouth's inward normal (how much of the chair's travel takes the
    container out); `disagree_m`: the two travel estimates' largest difference."""

    def __init__(self, clear_m, fwd_n, disagree_m, accel):
        self.clear_m = float(clear_m)
        self.fwd_n = float(fwd_n)
        self.disagree_m = float(disagree_m)
        self.travel = Travel(accel)
        self.phase = BACK
        self.depth0 = None  # the depth at the first tick
        self.back_at_trigger = None
        self._centred_since = None

    def tick(self, now, stick, odom_vx, depth_fk, profile, arm_state=None):
        """`stick` (x right, y forward) or None (none fresh: centred); `odom_vx` the odometry's forward speed;
        `depth_fk` the held item's depth from FK of the measured joints (BACK only, else None); `arm_state` None
        (not started), "moving", "home" (ended at its goal) or "held" (ended short of it). Raises Stopped."""
        sx, sy = (0.0, 0.0) if stick is None else (float(stick[0]), float(stick[1]))
        self.travel.odometry(now, odom_vx)
        back = self.travel.back(now)
        gap = self.travel.disagreement()
        if self.phase == BACK and gap > self.disagree_m:
            raise Stopped(
                f"the chair's odometry and its commands disagree by {gap * 100:.0f} cm (odometry "
                f"{-self.travel.odom * 100:.0f} cm back, commands {-self.travel.model * 100:.0f} cm): the wheels "
                "slipped, the chair is blocked, or the odometry is wrong"
            )
        if math.hypot(sx, sy) <= CENTRED_MAX:
            self._centred_since = now if self._centred_since is None else self._centred_since
        else:
            self._centred_since = None
        step = Step(0.0, 0.0, self.phase)
        if self.phase == BACK:
            if self.depth0 is None:
                self.depth0 = float(depth_fk)
            out = -(float(depth_fk) - back * self.fwd_n)
            need = self.depth0 + self.clear_m
            step.out_m = out
            step.frac = min(1.0, max(0.0, (out + self.depth0) / need)) if need > 0 else 1.0
            if out >= self.clear_m:
                self.phase, self.back_at_trigger = RETRACT, back
                step.phase, step.start_retract = RETRACT, True
        elif self.phase == RETRACT and arm_state in ("home", "held"):
            self.phase = DRIVE if arm_state == "home" else HELD
            step.phase = self.phase
        centred = self._centred_since is not None and now - self._centred_since >= CENTRED_S
        if self.phase in (DRIVE, HELD) and centred:
            self.phase = step.phase = DONE
            return step
        if self.phase == DRIVE:
            step.v, step.w = stick_twist(sx, sy, profile)
        elif self.phase != DONE:
            step.v = min(0.0, stick_twist(0.0, sy, profile)[0])  # the pull back only
        self.travel.command(now, step.v)
        return step


def run(io, logic, retract):
    """The drive-out loop at RATE_HZ until Logic says DONE. `io`: checkpoint(), now(), sleep(s), odom_vx() (raises
    when stale), stick() ((x, y) or None), depth() (FK of the measured joints), profile(), send(v, w) (raises when
    the base left SHARED), stop() (never raises), show(step), log(msg). `retract(back_m)`: the arm's return, run in
    a thread: True at its goal, False held short of it; it raises for a stop. Returns a summary. Any exception stops
    the chair (stop(), then the engine's own zero twists and IDLE) and goes up at once: the engine's end of the
    action then cancels the arm's move, if one is running, so the arm stops too."""
    result, thread, failed = {}, None, True

    def go(back_m):
        try:
            result["home"] = bool(retract(back_m))
        except BaseException as exc:  # noqa: BLE001 -- the loop raises it on its next tick
            result["error"] = exc

    try:
        while True:
            io.checkpoint()
            now = io.now()
            arm_state = None
            if thread is not None:
                if "error" in result:
                    raise result["error"]
                arm_state = "moving" if thread.is_alive() else ("home" if result.get("home") else HELD)
            depth = io.depth() if logic.phase == BACK else None  # from the trigger the arm's thread owns the sim
            step = logic.tick(now, io.stick(), io.odom_vx(), depth, io.profile(), arm_state)
            if step.phase == DONE:
                break
            io.send(step.v, step.w)
            if step.start_retract:
                io.log(
                    f"drive-out: the container is {step.out_m * 100:.0f} cm out of the mouth after "
                    f"{logic.back_at_trigger * 100:.0f} cm backed (odometry {-logic.travel.odom * 100:.0f}, "
                    f"commands {-logic.travel.model * 100:.0f}): the arm goes home while the chair drives"
                )
                thread = threading.Thread(target=go, args=(logic.back_at_trigger,), name="drive-out-arm", daemon=True)
                thread.start()
            io.show(step)
            io.sleep(1.0 / RATE_HZ)
        failed = False
    finally:
        io.stop()
        if thread is not None:
            thread.join(JOIN_S if failed else None)
    return dict(
        depth_at_start_m=round(logic.depth0, 3),
        backed_at_trigger_m=round(logic.back_at_trigger, 3),
        odometry_back_m=round(-logic.travel.odom, 3),
        commanded_back_m=round(-logic.travel.model, 3),
        arm_home=bool(result.get("home")),
        clear_m=logic.clear_m,
    )


class Clock:
    """The real clock and sleep, for run()'s io."""

    now = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)
