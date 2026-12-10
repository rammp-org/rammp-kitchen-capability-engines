"""The lid carried by the user's joystick (--hand-carry; 2026-12-10, the owner: "as soon as we detect and grab the
lid up, the user should be able to move the joystick to make the lid go back, and the UI should have a button
that says Place here; once we hit that the arm should extend down and put it, and extend back up as much as we
did, then follow the reverse motion back home").

From the lift's top (the lid in the fingers, read so by _lift_top), instead of the planned carry to the spot chosen
before the press:

1. HAND OVER. The run asks the engine for the carry (LINE_UP_MARK {"carry": {...}}): the engine puts the wheelchair
   base in SHARED (the joystick's twists come to the computer and the chair stands still) and shows Place here
   and Stop; it answers {"carry": "go"} (or {"stop": true}: the lid goes back on the box, put_lid_back).
2. THE CARRY. A streamed servo on the driver's `ee_twist` controller (/open_stream, /setpoint/twist,
   /close_stream: one process alone commands the arm, the run's): the joystick (rammp_peripheral_interfaces
   XYTwist on /rammp/joystick/xy_twist, x + right, y + forward) slides a target for the tool over the table, the
   hand held at the lift top's attitude and HAND_RAISE_M over the lift's top (the lid clear of the box's rim);
   the servo tracks it (KP, capped MAX_LIN / MAX_ANG). The target stays inside HAND_BOX_M of the lift's top and
   at least HAND_MIN_REACH_M from the arm's axis; a stick older than JOY_TIMEOUT_S, or never seen at neutral
   since the carry began, moves nothing. The tool's path is kept every PATH_STEP_M.
3. PLACE HERE. The engine's {"place": true}: the stream closes on its hold, and the set-down is
   reach_lid_off's own from where the hand stands: 'place:down' to SETDOWN_SLOW_M over where the lid meets the
   table the box stands on, 'place:touch' slowly SETDOWN_PAST_M past it, watched by the SetdownContact
   (watch_setdown); the release, and the retreat straight back up to where Place here was pressed
   (_release_and_home with home = the way back below).
4. THE WAY BACK. The kept path reversed, a compliant line through it, to the carry's start, and down to the lift's
   top; home from there as every run's home flies (core's planned home, after the release's retreat).

A cancel (the panel's Stop, the orchestrator's) is the run's Ctrl+C: the stream closes on its hold (zero twist)
and the lid stays in the fingers, the arm holding where it stands, as for any stop of a carry.
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

from box_opening import LOGGER as log

# the carry's servo
RATE_HZ = 50.0
STREAM_TIMEOUT_S = 1.0  # the driver closes the stream when setpoints stop for this long (> 1 / RATE_HZ)
# A pose stream, not a twist: the hand goes to where it is told to be, so a late setpoint holds it there instead of
# carrying it on at the last speed. The run's other threads (its cameras' grabbers, the video) held its loop up 404 ms
# once on snorlax (12-10 09:12), past a twist stream's 0.3 s timeout: the driver closed it
CONTROLLER = "ee_pose_position"
MAX_SPEED = 0.06  # m/s: how fast the stick slides the target, full deflection
EXPO = 2.0  # the stick's magnitude shaped (1 = linear): fine moves near neutral
DEADZONE = 0.08
KP, KP_ANG = 2.0, 2.0  # 1/s
MAX_LIN, MAX_ANG = 0.10, 0.4  # m/s, rad/s
MAX_LEAD_M = 0.04  # the target never leads the tool by more than this
JOY_TIMEOUT_S = 0.25
JOY_TOPIC = "/rammp/joystick/xy_twist"
# where the lid may go
HAND_RAISE_M = 0.06  # the hand over the lift's top while carried
HAND_BOX_M = 0.35  # the target within this of the lift's top, in x and y
HAND_MIN_REACH_M = 0.30  # ... and at least this far from the arm's base axis
HAND_CARRY_MAX_S = 300.0  # no Place here within this: the lid goes back on the box
PATH_STEP_M = 0.01
GO_WAIT_S = 15.0  # the engine's go (the chair in SHARED) within this, or no carry
WAY_BACK_SPEED = 0.06  # m/s along the kept path
WAY_BACK_EVERY = 3  # every this many kept points (PATH_STEP_M apart) on the way back


class _Joy:
    """The newest XYTwist and when it came."""

    def __init__(self):
        self.x = self.y = 0.0
        self.at = None

    def __call__(self, msg):
        x, y = float(msg.x), float(msg.y)
        if math.isfinite(x) and math.isfinite(y):
            self.x, self.y, self.at = x, y, time.monotonic()

    def stick(self):
        """(right, forward) in [-1, 1] after the deadzone and the expo, or None when it is stale."""
        if self.at is None or time.monotonic() - self.at > JOY_TIMEOUT_S:
            return None
        v = np.array([self.x, self.y], float)
        r = float(np.linalg.norm(v))
        if r <= DEADZONE:
            return np.zeros(2)
        r1 = min(1.0, (r - DEADZONE) / (1.0 - DEADZONE))
        return v / r * r1**EXPO


def _rot_err(R_goal, R):
    """The rotation vector taking R to R_goal, in the base's axes."""
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R_goal @ R.T).as_rotvec()


def clamp_target(target, start_xy):
    """The target's x, y kept inside HAND_BOX_M of `start_xy` and HAND_MIN_REACH_M from the arm's axis."""
    t = np.asarray(target, float).copy()
    t[0] = min(max(t[0], start_xy[0] - HAND_BOX_M), start_xy[0] + HAND_BOX_M)
    t[1] = min(max(t[1], start_xy[1] - HAND_BOX_M), start_xy[1] + HAND_BOX_M)
    r = math.hypot(t[0], t[1])
    if r < HAND_MIN_REACH_M:
        k = HAND_MIN_REACH_M / max(r, 1e-6)
        t[0], t[1] = t[0] * k, t[1] * k
    return t


def servo_twist(target, p, R_goal, R):
    """The twist (6, arm_mount axes) that moves the tool at `p` (attitude R) toward `target` (attitude R_goal)."""

    def cap(v, m):
        n = float(np.linalg.norm(v))
        return v if n <= m else v * (m / n)

    lin = cap(KP * (np.asarray(target, float) - np.asarray(p, float)), MAX_LIN)
    ang = cap(KP_ANG * _rot_err(R_goal, R), MAX_ANG)
    return np.r_[lin, ang]


def ask_engine(ear, out, n=1):
    """The carry asked of the engine and its answer: True on its go (the chair in SHARED), False on a stop, the
    pipe's end or GO_WAIT_S without one."""
    ear.again()
    out.write("@@ " + json.dumps({"carry": {"n": n}}) + "\n")
    out.flush()
    t0 = time.monotonic()
    while time.monotonic() - t0 < GO_WAIT_S:
        if ear.stop:
            return False
        if ear.carry_go:
            return True
        time.sleep(0.02)
    return False


class _Io:
    """The carry's own ROS node, spun on its own thread: the stick, the joint states (into the run's client, as its
    own /joint_states callback keeps them) and the driver's /stream_status. The run's node is never spun here: its
    camera callbacks took long enough that the stream missed its STREAM_TIMEOUT_S (snorlax 12-10 09:07: the
    driver's stream closed, 7160 setpoints rejected, the arm never moved)."""

    def __init__(self, client):
        import threading

        import rclpy
        from rammp_arm_interfaces.msg import StreamStatus
        from rammp_peripheral_interfaces.msg import XYTwist
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import JointState

        self.node = rclpy.create_node("box_opening_hand_carry")
        self.joy = _Joy()
        self.stream_open = None  # the driver's /stream_status open, as last heard
        self.ee = None  # (position, quat xyzw) of /ee_state's frame in arm_mount, as last heard
        from rammp_arm_interfaces.msg import EeState

        self.node.create_subscription(EeState, "/ee_state", self._on_ee, qos_profile_sensor_data)
        self.node.create_subscription(XYTwist, JOY_TOPIC, self.joy, qos_profile_sensor_data)
        self.node.create_subscription(JointState, "/joint_states", client._js_cb, qos_profile_sensor_data)
        latched = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.node.create_subscription(StreamStatus, "/stream_status", self._on_status, latched)
        self._exe = SingleThreadedExecutor()
        self._exe.add_node(self.node)
        self._thread = threading.Thread(target=self._spin, name="hand-carry-io", daemon=True)
        self._stop = False
        self._thread.start()

    def _on_ee(self, msg):
        p, o = msg.pose.position, msg.pose.orientation
        self.ee = (np.array([p.x, p.y, p.z], float), np.array([o.x, o.y, o.z, o.w], float))

    def _on_status(self, msg):
        self.stream_open = bool(msg.open)

    def _spin(self):
        while not self._stop:
            try:
                self._exe.spin_once(timeout_sec=0.01)
            except Exception:  # noqa: BLE001 -- the context shut down as the run ends
                return

    def close(self):
        self._stop = True
        self._thread.join(timeout=1.0)
        try:
            self._exe.remove_node(self.node)
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass


class _Stream:
    """The driver's streaming session on CONTROLLER from the carry's node (capability_engine's Stream, as the run
    has no self.arm): open, send twists, close on the hold (zeros). The node is spun elsewhere (_Io)."""

    def __init__(self, node):
        from rammp_arm_interfaces.msg import PoseSetpoint
        from rammp_arm_interfaces.srv import CloseStream, OpenStream
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

        self._msg = PoseSetpoint
        self._open = node.create_client(OpenStream, "/open_stream")
        self._close = node.create_client(CloseStream, "/close_stream")
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self._pub = node.create_publisher(PoseSetpoint, "/setpoint/pose", qos)
        self.hold = None  # the pose sent at the open and the close: where the hand stands
        self._OpenReq, self._CloseReq = OpenStream.Request, CloseStream.Request
        self.opened = False

    @staticmethod
    def _call(client, req, timeout_s=3.0):
        if not client.wait_for_service(timeout_sec=timeout_s):
            return None
        fut = client.call_async(req)
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < timeout_s:
            time.sleep(0.005)
        return fut.result() if fut.done() else None

    def open(self):
        """None, or why the driver would not open it."""
        t0 = time.monotonic()
        while self._pub.get_subscription_count() == 0 and time.monotonic() - t0 < 2.0:
            time.sleep(0.02)  # the driver's subscriber matched first, or the first setpoints go nowhere
        res = self._call(self._open, self._OpenReq(controller=CONTROLLER, timeout_s=STREAM_TIMEOUT_S))
        if res is None:
            return "/open_stream did not answer"
        if not res.accepted:
            return "/open_stream refused (%s) %s" % (res.error_code, res.message)
        self.opened = True
        if self.hold is not None:
            self.send(*self.hold)  # at once: the driver's timeout runs from the open
        return None

    def send(self, pos, quat):
        m = self._msg()
        p, o = m.pose.position, m.pose.orientation
        p.x, p.y, p.z = (float(v) for v in pos)
        o.x, o.y, o.z, o.w = (float(v) for v in quat)
        self._pub.publish(m)

    def close(self, hold=None):
        if not self.opened:
            return
        self.opened = False
        if hold is not None:
            self.send(*hold)
        res = self._call(self._close, self._CloseReq(), timeout_s=1.0)
        if res is None:
            log.warning("[hand_carry] /close_stream did not answer")


def carry_by_hand(ctx, ear, out=None):
    """Steps 1-2: the engine's go, then the joystick's carry until Place here. Returns (placed, path, why):
    `placed` True with the hand where Place here was pressed, `path` the tool positions kept from the carry's
    start (the lift's top) to there; False with why (no go, a stop, the time, the stream refused or closed by the
    driver) and the hand where the stream left it (still at the lift's top when it never opened)."""
    from box_opening.runtime import approach

    out = sys.stdout if out is None else out
    try:
        from rammp_peripheral_interfaces.msg import XYTwist  # noqa: F401 -- the image has the joystick's type
    except ImportError:
        return False, [], "rammp_peripheral_interfaces is not in this image: no joystick"
    if not ask_engine(ear, out):
        return False, [], "the engine did not hand the joystick over (the chair not in SHARED, or Stop)"
    chain = approach._chain()
    io = _Io(ctx.client)
    stream = _Stream(io.node)
    t_ee = time.monotonic()
    while io.ee is None and time.monotonic() - t_ee < 2.0:
        time.sleep(0.02)
    if io.ee is None:
        io.close()
        return False, [], "no /ee_state from the driver: the pose stream has nothing to start from"
    time.sleep(0.1)  # the joint states into the client from this node too
    p0 = np.asarray(chain.fk(ctx.client.joints())[1], float)
    # the setpoint is /ee_state's frame: the tool's move, the same move of that frame (the hand is never turned,
    # and the chain's root is arm_mount)
    ee0_pos, ee0_quat = io.ee
    stream.hold = (ee0_pos, ee0_quat)
    target = p0.copy()  # raised to HAND_RAISE_M at MAX_SPEED: a pose stream goes where it is told at once
    raise_z = float(p0[2]) + HAND_RAISE_M
    path = [p0.copy()]
    neutral = False  # the stick seen at neutral since the carry began: nothing moves before
    ticks, slow, worst = 0, 0, 0.0
    try:
        why = stream.open()
        if why is not None:
            return False, [], why
        log.info(
            "[hand_carry] CARRY: the stream is open (%s); the joystick moves the lid, Place here sets it down"
            % CONTROLLER
        )
        t0 = last = time.monotonic()
        period = 1.0 / RATE_HZ
        while True:
            if ear.stop:
                return False, path, "stopped"
            if ear.place:
                stream.close(hold=(ee0_pos + (target - p0), ee0_quat))
                log.info(
                    "[hand_carry] PLACE HERE after %.1f s, %d ticks (%d over %.0f ms, worst %.0f ms)"
                    % (time.monotonic() - t0, ticks, slow, 1000 * STREAM_TIMEOUT_S / 2, 1000 * worst)
                )
                return True, path, None
            now = time.monotonic()
            if now - t0 > HAND_CARRY_MAX_S:
                return False, path, "no Place here within %.0f s" % HAND_CARRY_MAX_S
            if io.stream_open is False and now - t0 > 0.5:
                stream.opened = False  # the driver closed it: no CloseStream, which would close another's
                return False, path, "the driver closed the stream (worst tick %.0f ms)" % (1000 * worst)
            p = np.asarray(chain.fk(ctx.client.joints())[1], float)
            # the target's step: at most two ticks' worth, so a stall (the run's other threads) is lost time, never
            # a jump the hand catches up on (the bench: after 0.47 s stalls the hand surged to 10 cm/s)
            dt = min(now - last, 2.0 / RATE_HZ)
            target[2] = min(raise_z, float(target[2]) + MAX_SPEED * dt)
            s = io.joy.stick()
            if s is not None and not neutral and float(np.linalg.norm(s)) == 0.0:
                neutral = True
                log.info("[hand_carry] the stick is at neutral: it moves the lid from now")
            if s is not None and neutral:
                # stick right is the user's right: -y in the arm's frame (x ahead, y left); forward is +x
                step = MAX_SPEED * dt * np.array([s[1], -s[0], 0.0])
                nxt = clamp_target(target + step, p0[:2])
                if float(np.linalg.norm(nxt[:2] - p[:2])) <= MAX_LEAD_M:
                    target = nxt
            gap = now - last
            ticks, worst = ticks + 1, max(worst, gap if ticks else 0.0)
            slow += gap > STREAM_TIMEOUT_S / 2
            last = now
            stream.send(ee0_pos + (target - p0), ee0_quat)
            if float(np.linalg.norm(p - path[-1])) >= PATH_STEP_M:
                path.append(p.copy())
            time.sleep(max(0.0, period - (time.monotonic() - now)))
    finally:
        stream.close(hold=None if io.ee is None else io.ee)
        io.close()


def way_back(ctx, path, quat, world, start_joints):
    """Step 4's leg: the kept path reversed, from where the release's retreat ends (the hand where Place here was
    pressed) to the lift's top, a compliant line through each point at the lift top's attitude `quat`. None when
    no line solves (the planned home from where the retreat ends instead)."""
    from box_opening.runtime import approach
    from box_opening.tasks import depth_press as dp

    chain = approach._chain()
    pts, q = [], [float(v) for v in start_joints]
    for xyz in reversed(path[:-1]):
        seg, why = chain.straight_line(q, [float(v) for v in xyz], quat)
        if seg is None:
            log.info("[hand_carry] the way back does not solve (%s): home is planned instead" % why)
            return None
        pts.extend([[float(v) for v in p] for p in (seg[1:] if pts else seg)])
        q = pts[-1]
    if len(pts) < 2:
        return None
    return dp.compliant_line(ctx, "lid:way_back", pts, quat, WAY_BACK_SPEED, world)
