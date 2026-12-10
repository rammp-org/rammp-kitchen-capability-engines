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
   /close_stream) on /ee_state, at RATE_HZ, from a process of its own the run starts and waits on (_carry_child:
   nothing else then commands the arm; the run's other threads cannot hold it up), kept off the joint limits
   (LimitGuard): the joystick (rammp_peripheral_interfaces
   XYTwist on /rammp/joystick/xy_twist, x + right, y + forward) slides a target for the tool over the table, the
   hand held at the lift top's attitude and HAND_RAISE_M over the lift's top (the lid clear of the box's rim);
   the servo tracks it (KP, capped MAX_LIN / MAX_ANG). The target stays inside HAND_BOX_M of the lift's top and
   at least HAND_MIN_REACH_M from the arm's axis; a stick older than JOY_TIMEOUT_S, or never seen at neutral
   since the carry began, moves nothing. The tool's path is kept every PATH_STEP_M.
3. PLACE HERE. The engine's {"place": true}: the stream closes on its hold, and the set-down is
   reach_lid_off's own from where the hand stands: 'place:down' to SETDOWN_SLOW_M over where the lid meets the
   table the box stands on, 'place:touch' slowly SETDOWN_PAST_M past it, watched by the SetdownContact
   (watch_setdown); the release, and the retreat straight back up to where Place here was pressed
   (_release_and_home with home = the way back below). The run's joints are read fresh first (fresh_joints); where
   no straight line leaves from there, the lid goes back along the user's path to the nearest point one does.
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
STREAM_TIMEOUT_S = 0.2  # the driver closes the stream when setpoints stop for this long (> 1 / RATE_HZ)
# A twist stream, as the arm panel's jog: the pose stream did not move the arm (12-10 10:21). Streamed from a process
# of its own (_carry_child): from the run's, its other threads held a tick up 404 ms (12-10 09:12) and the driver
# closed the stream
CONTROLLER = "ee_twist"
CHILD_START_S = 15.0  # the stream's process up and its stream open within this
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
# The set-down at the user's spot, gentler than the planned one's (SETDOWN_PAST_M 8 mm, PLACE_TOUCH_SPEED): snorlax
# 12-10 10:36, the lid met the table 9 mm above where the scene camera's table put it, the touch pressed on toward
# its end 17 mm under it in RIGID, and the driver's contact monitor halted the arm (joint 2) before the set-down's
# watch let go. Half the touch's speed, half as far past; the gains stay the run's (the watch is tuned on them)
TOUCH_SPEED_SCALE = 0.5
SETDOWN_PAST_M = 0.004
LIMIT_GUARD_RAD = 0.20  # the carry stops a way that brings a joint this close to its limit (LimitGuard)
LIMIT_RELEASE_RAD = 0.05
LIMIT_FLOOR_RAD = 0.08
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


class LimitGuard:
    """The carry kept off the arm's joint limits (snorlax 12-10 11:04: the servo held the hand's attitude and drove
    arm_joint_6 onto its limit, -2.09 rad, and no line down could leave from there). Fed the least room any joint
    with limits has to them (rad) each tick and the direction the target last stepped: where that room is under
    LIMIT_GUARD_RAD and closing, the target stops (hold()) and no step with any part along that direction is taken
    (allow()) until the room is back over LIMIT_GUARD_RAD + LIMIT_RELEASE_RAD; under LIMIT_FLOOR_RAD only a step
    back against it is."""

    def __init__(self):
        self.prev = None
        self.blocked = None  # the unit xy direction refused
        self.last_dir = None  # the unit xy direction of the last step taken
        self.hold = False  # the target to be brought back to the hand now

    def update(self, room):
        """This tick's least room (None: no joint states)."""
        self.hold = False
        if room is None:
            return
        closing = self.prev is not None and room < self.prev - 1e-4
        if room < LIMIT_GUARD_RAD and closing and self.last_dir is not None:
            if self.blocked is None or float(np.dot(self.blocked, self.last_dir)) < 0.99:
                self.hold = True
            self.blocked = self.last_dir
        elif self.blocked is not None and room > LIMIT_GUARD_RAD + LIMIT_RELEASE_RAD:
            self.blocked = None
        self.prev = room

    def allow(self, step_xy, room):
        n = float(np.linalg.norm(step_xy))
        if n < 1e-12:
            return True
        d = np.asarray(step_xy, float) / n
        if self.blocked is not None and float(np.dot(d, self.blocked)) > 0.0:
            return False
        if room is not None and room < LIMIT_FLOOR_RAD and self.last_dir is not None:
            if float(np.dot(d, self.last_dir)) > -0.5:
                return False
        return True

    def took(self, step_xy):
        n = float(np.linalg.norm(step_xy))
        if n > 1e-12:
            self.last_dir = np.asarray(step_xy, float) / n


def limit_room(q, limits):
    """The least room (rad) any joint with limits ((lo, hi), None for a continuous one) has to them at `q`."""
    rooms = [min(v - lo, hi - v) for v, (lo, hi) in zip(q, limits, strict=False) if lo is not None and hi is not None]
    return float(min(rooms)) if rooms else None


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


def _carry_child(conn, p0_tool, limits=None):
    """The carry's streaming loop, in a process of its own (the arm panel's jog, kinova_gen3_panel, streams from its
    own process too): its own rclpy, node and interpreter, so nothing of the run's (its cameras' grabbers, its
    video, the GIL) holds it up. Answers on `conn`: ("open", None) or ("fail", why) once, then, at the end, ("done",
    placed, why, path, worst_ms). Hears "place" or "stop" on it; the pipe's end (the run gone) is a stop."""
    import signal
    import threading

    import rclpy
    from rammp_arm_interfaces.msg import EeState, StreamStatus, TwistSetpoint
    from rammp_arm_interfaces.srv import CloseStream, OpenStream
    from rammp_peripheral_interfaces.msg import XYTwist
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
        qos_profile_sensor_data,
    )
    from scipy.spatial.transform import Rotation

    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the run's Ctrl+C is the run's: it says "stop" down the pipe
    rclpy.init()
    node = rclpy.create_node("box_opening_hand_carry")
    joy = _Joy()
    st = {"ee": None, "ee_at": 0.0, "open": None, "room": None}
    names = ["arm_joint_%d" % i for i in range(1, 8)]

    def on_js(m):
        if not limits:
            return
        idx = {n: i for i, n in enumerate(m.name)}
        try:
            q = [float(m.position[idx[n]]) for n in names]
        except (KeyError, IndexError):
            return
        st["room"] = limit_room(q, limits)

    def on_ee(m):
        p, o = m.pose.position, m.pose.orientation
        R = Rotation.from_quat([o.x, o.y, o.z, o.w]).as_matrix()
        st["ee"], st["ee_at"] = (np.array([p.x, p.y, p.z], float), R), time.monotonic()

    def on_status(m):
        st["open"] = bool(m.open)

    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(XYTwist, JOY_TOPIC, joy, qos_profile_sensor_data)
    node.create_subscription(EeState, "/ee_state", on_ee, qos_profile_sensor_data)
    node.create_subscription(StreamStatus, "/stream_status", on_status, latched)
    from sensor_msgs.msg import JointState

    node.create_subscription(JointState, "/joint_states", on_js, qos_profile_sensor_data)
    guard = LimitGuard()
    held_off = 0  # ticks the guard held a way off
    open_cli = node.create_client(OpenStream, "/open_stream")
    close_cli = node.create_client(CloseStream, "/close_stream")
    sp_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
    pub = node.create_publisher(TwistSetpoint, "/setpoint/twist", sp_qos)
    exe = SingleThreadedExecutor()
    exe.add_node(node)
    spinning = {"on": True}

    def spin():
        while spinning["on"]:
            try:
                exe.spin_once(timeout_sec=0.005)
            except Exception:  # noqa: BLE001 -- shutting down
                return

    threading.Thread(target=spin, daemon=True).start()

    def call(cli, req, timeout_s):
        if not cli.wait_for_service(timeout_sec=timeout_s):
            return None
        fut = cli.call_async(req)
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < timeout_s:
            time.sleep(0.002)
        return fut.result() if fut.done() else None

    def send(tw):
        m = TwistSetpoint()
        lin, ang = m.twist.linear, m.twist.angular
        lin.x, lin.y, lin.z, ang.x, ang.y, ang.z = (float(v) for v in tw)
        pub.publish(m)

    opened, placed, why, path, worst = False, False, None, [], 0.0
    try:
        t0 = time.monotonic()
        while st["ee"] is None and time.monotonic() - t0 < 3.0:
            time.sleep(0.01)
        if st["ee"] is None:
            conn.send(("fail", "no /ee_state from the driver"))
            return
        while pub.get_subscription_count() == 0 and time.monotonic() - t0 < 3.0:
            time.sleep(0.01)  # the driver's subscriber matched first, or the first setpoints go nowhere
        ee0, R0 = st["ee"]
        res = call(open_cli, OpenStream.Request(controller=CONTROLLER, timeout_s=STREAM_TIMEOUT_S), 3.0)
        if res is None or not res.accepted:
            conn.send(("fail", "/open_stream %s" % ("did not answer" if res is None else "refused: %s" % res.message)))
            return
        opened = True
        send(np.zeros(6))
        conn.send(("open", None))
        target = ee0.copy()  # raised to HAND_RAISE_M at MAX_SPEED, then slid by the stick
        raise_z = float(ee0[2]) + HAND_RAISE_M
        path = [ee0.copy()]
        neutral, period = False, 1.0 / RATE_HZ
        t_open = last = time.monotonic()
        while True:
            try:
                if conn.poll():
                    msg = conn.recv()
                    if msg == "place":
                        placed = True
                        break
                    why = "stopped"
                    break
            except (EOFError, OSError):
                why = "the run is gone"
                break
            now = time.monotonic()
            gap, last = now - last, now
            worst = max(worst, gap)
            if st["open"] is False and now - t_open > 0.5:
                why, opened = "the driver closed the stream (worst tick %.0f ms)" % (1000 * worst), None
                break
            if now - t_open > HAND_CARRY_MAX_S:
                why = "no Place here within %.0f s" % HAND_CARRY_MAX_S
                break
            ee = st["ee"]
            if ee is None or now - st["ee_at"] > 0.2:
                send(np.zeros(6))  # no fresh pose: nothing to servo on, the hand held
            else:
                p, R = ee
                dt = min(gap, 2.0 / RATE_HZ)
                target[2] = min(raise_z, float(target[2]) + MAX_SPEED * dt)
                s = joy.stick()
                if s is not None and not neutral and float(np.linalg.norm(s)) == 0.0:
                    neutral = True
                room = st["room"]
                guard.update(room)
                if guard.hold:
                    target[:2] = p[:2]  # stopped where the hand is: a joint closing on its limit
                if s is not None and neutral:
                    # stick right is the user's right: -y in the arm's frame (x ahead, y left); forward is +x
                    nxt = clamp_target(target + MAX_SPEED * dt * np.array([s[1], -s[0], 0.0]), ee0[:2])
                    step = nxt[:2] - target[:2]
                    if not guard.allow(step, room):
                        held_off += 1
                    elif float(np.linalg.norm(nxt[:2] - p[:2])) <= MAX_LEAD_M:
                        target = nxt
                        guard.took(step)
                send(servo_twist(target, p, R0, R))
                if float(np.linalg.norm(p - path[-1])) >= PATH_STEP_M:
                    path.append(p.copy())
            time.sleep(max(0.0, period - (time.monotonic() - now)))
    finally:
        if opened is not False:
            # always closed, even where /stream_status said it was: a session left open refuses every goal after
            # it (12-10 10:22: the put-back refused, "a stream session open")
            for _ in range(3):
                send(np.zeros(6))
                time.sleep(0.01)
            call(close_cli, CloseStream.Request(), 1.0)
        try:
            tool_path = [(np.asarray(p0_tool) + (q - path[0])).tolist() for q in path] if path else []
            conn.send(("done", placed, why, tool_path, 1000.0 * worst, held_off))
        except (EOFError, OSError, BrokenPipeError):
            pass
        spinning["on"] = False
        try:
            node.destroy_node()
            rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass


def carry_by_hand(ctx, ear, out=None):
    """Steps 1-2: the engine's go, then the joystick's carry until Place here, streamed by a process of its own
    (_carry_child). Returns (placed, path, why): `placed` True with the hand where Place here was pressed, `path`
    the tool positions kept from the carry's start (the lift's top) to there; False with why (no go, a stop, the
    time, the stream refused or closed by the driver) and the hand where the stream left it."""
    import multiprocessing

    from box_opening.runtime import approach

    out = sys.stdout if out is None else out
    try:
        from rammp_peripheral_interfaces.msg import XYTwist  # noqa: F401 -- the image has the joystick's type
    except ImportError:
        return False, [], "rammp_peripheral_interfaces is not in this image: no joystick"
    if not ask_engine(ear, out):
        return False, [], "the engine did not hand the joystick over (the chair not in SHARED, or Stop)"
    chain = approach._chain()
    p0 = np.asarray(chain.fk(ctx.client.joints())[1], float)
    limits = [tuple(lim) for lim in getattr(chain, "limits", None) or []] or None
    mp = multiprocessing.get_context("spawn")
    here, there = mp.Pipe()
    proc = mp.Process(target=_carry_child, args=(there, p0.tolist(), limits), name="hand-carry", daemon=True)
    proc.start()
    told, result = None, None
    try:
        t0 = time.monotonic()
        while not here.poll(0.05):
            if time.monotonic() - t0 > CHILD_START_S or not proc.is_alive():
                return False, [], "the carry's stream process did not start"
        kind, why = here.recv()
        if kind != "open":
            return False, [], why
        log.info(
            "[hand_carry] CARRY: the stream is open (%s, its own process); the joystick moves the lid" % CONTROLLER
        )
        while result is None:
            if told is None and (ear.place or ear.stop):
                told = "place" if ear.place and not ear.stop else "stop"
                here.send(told)
            if here.poll(0.02):
                result = here.recv()
            elif not proc.is_alive():
                return False, [], "the carry's stream process ended without a word"
    finally:
        if result is None and proc.is_alive():
            try:
                here.send("stop")  # a Ctrl+C (the run's cancel) or an error here: the stream closed on its hold
            except (OSError, BrokenPipeError):
                pass
            t1 = time.monotonic()
            while time.monotonic() - t1 < 2.0 and proc.is_alive():
                if here.poll(0.05):
                    result = here.recv()
                    break
        proc.join(timeout=2.0)
        if proc.is_alive():
            proc.terminate()
    _kind, placed, why, path, worst, held_off = result
    log.info(
        "[hand_carry] %s, %d path points, worst tick %.0f ms%s"
        % (
            "PLACE HERE" if placed else "the carry ended (%s)" % why,
            len(path),
            worst,
            ", the lid held off a joint limit for %.1f s" % (held_off / RATE_HZ) if held_off else "",
        )
    )
    return bool(placed), [np.asarray(p, float) for p in path], why


def fresh_joints(client, settle_s=0.3, timeout_s=3.0):
    """The arm's joints now: the run's node spun (`settle_s`, then until a joint state comes) past whatever it
    kept from before the carry. The carry streams from its own process, so the run's node heard no joint state
    while it moved (snorlax 12-10 10:32: the set-down was planned from where the lift had ended, 1.258 rad from
    the arm, and refused at the runner's start gate)."""
    import rclpy

    t0 = time.monotonic()
    while time.monotonic() - t0 < settle_s:
        rclpy.spin_once(client.node, timeout_sec=0.02)
    client._q = None  # only a joint state heard from here on
    while client._q is None and time.monotonic() - t0 < settle_s + timeout_s:
        rclpy.spin_once(client.node, timeout_sec=0.02)
    return client.joints()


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
