"""The single ROS surface: the arm driver, the planner, the gripper, TF.

Two containers answer it, sheppy's arm module. The kinova-gen3-ros2 driver
executes (/execute_joint_trajectory), reports (/joint_states, the gripper
knuckle included) and takes gripper commands on /setpoint/gripper. The
RAMMP-CuRobo v2.1.0 planner plans (/rammp_curobo/plan_to_pose,
plan_to_joints, update_scene) and never moves anything. TF comes from
kinova_gen3_description's robot_state_publisher, which the launch starts.

The spec §6 hardening stands: the guard is ARMED by execution feedback
progress > 0 (never at goal-accept) and efforts come from the /joint_states
stream. What the driver does not check before it moves — the start state,
velocity limits, timing — is checked here (runtime/driver.py), and nothing
moves at all unless this client was armed by --execute. What the planner
calls a success is checked too (runtime/planner.py): a plan is handed on
only when it ends where it was asked (PlannerClient.PLAN_END_*), and never
as it came when the planner says it goes the long way round.
"""

import copy
import math
import sys
import threading
import time
from collections import deque, namedtuple

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from box_opening import LOGGER as log
from box_opening.constants import (  # noqa: F401 - GAINS_* are re-exported: callers name them client.GAINS_*
    COMPLIANT_RUN_GAINS,
    EXECUTE_ACTION,
    FINGERTIP_FRAMES,
    GAINS_CUSTOM,
    GAINS_MEDIUM,
    GAINS_RIGID,
    GAINS_SOFT,
    GAINS_STIFF,
    GRIPPER_FORCE,
    GRIPPER_SETPOINT_TOPIC,
    GRIPPER_SPEED,
    IMPEDANCE_NAMES,
    JOINT_VMAX,
    JOINTS,
    NODE_NAMESPACE,
    CustomGains,
)
from box_opening.runtime import driver, planner
from box_opening.runtime.abort import ArmHalted
from box_opening.runtime.approach import plan_with_vertical_approach
from box_opening.runtime.branches import joint_time, nearest_branch, planner_branch
from box_opening.runtime.stamps import set_stamp

# Interface packages are installed in the driver/planner containers and in
# ros2_ws on the bench, but may not be available on a fresh flatbot host.
# Wrap in try/except so that *importing* this module (launch file, CLI arg
# parsing) does not fail — instantiating PlannerClient still requires them.
try:
    from rammp_arm_interfaces.action import ExecuteJointTrajectory
    from rammp_arm_interfaces.msg import CollisionBox, GripperSetpoint
    from rammp_curobo_interfaces.action import PlanToJoints, PlanToPose
    from rammp_curobo_interfaces.srv import UpdateScene
except ImportError:
    CollisionBox = ExecuteJointTrajectory = GripperSetpoint = PlanToJoints = PlanToPose = UpdateScene = None


_GRIPPER_JOINT_HINTS = ("robotiq", "knuckle", "finger")

# how PlannerClient.execute begins the message of a "failed" goal the driver never took: nothing sent,
# or the driver rejected it. Every other "failed" went to the arm, which may have moved. Read by the
# lift's back-out alone (reach_lid_off._never_taken): a lid in the air is put back on the box only after
# the run's own refusal, never on these words (PR #87 review C5, 2026-12-03)
NOT_TAKEN = (
    "motion disabled",
    "execute_joint_trajectory not available",
    "no fresh /joint_states",
    "refused before sending",
    "goal rejected by the driver",
)

# the arm driver's contact monitor and its force estimate (kinova_gen3_ros2): the residual r
# (sensor_msgs/JointState, effort = r in N·m, 50 Hz, published with contact_debug_topic on),
# the tool's state with the driver's estimate of the external wrench (rammp_arm_interfaces/
# EeState, arm_mount), and the thresholds' service (SetContactThresholds, interfaces >= 2.0)
CONTACT_RESIDUAL_TOPIC = "/contact_monitor/residual"
EE_STATE_TOPIC = "/ee_state"
CONTACT_THRESHOLDS_SERVICE = "/set_contact_thresholds"
# The arm driver's own speed scale on /diagnostics (kinova_gen3_ros2 speed_scale_param.cpp, driver #114): a status
# "<node>: Speed scale", "arm motions at 0.50x", whose value `global_speed_scale` is the live parameter of that name,
# in [0.01, 1.0]. It slows every motion the driver plays, and anyone may set it at any time with no token: on
# 2026-12-04 21:15:40 UTC it went to 0.50 (the arm control panel's slider defaults to 50 %) and every run after it
# flew at half its plan, the record silent on why (speed-arm-capabilities.md). press_demo.driver_speed says it
SPEED_SCALE_STATUS = "Speed scale"
SPEED_SCALE_KEY = "global_speed_scale"


def speed_scale_from(msg):
    """The driver's speed scale a DiagnosticArray `msg` says (its SPEED_SCALE_STATUS's SPEED_SCALE_KEY), or None
    where it says none: no such status in it (another node's), or a value that is no number in (0, 1]."""
    for st in getattr(msg, "status", ()):
        if not str(getattr(st, "name", "")).endswith(SPEED_SCALE_STATUS):
            continue
        for kv in getattr(st, "values", ()):
            if str(kv.key) != SPEED_SCALE_KEY:
                continue
            try:
                scale = float(kv.value)
            except (TypeError, ValueError):
                return None
            return scale if 0.0 < scale <= 1.0 else None
    return None


# ExecuteJointTrajectory.Goal.control_mode / .preemption (rammp_arm_interfaces)
POSITION = 0
IMPEDANCE = 1
QUEUE = 0
LATEST_WINS = 1  # replaces the goal running, and any queued behind it, at once (release and hold only)
# A stroke its stop_when stops where it asks to be held (its stop_hold: the press's touch, press_contact.PressContact)
# is stopped by that hold, sent LATEST_WINS at once in place of the goal (the driver swaps it in on its next 1 ms
# tick; the stroke ends PREEMPTED), where until 2026-12-07 it was cancelled, the cancel's result waited for, and the
# hold sent after (depth_press.compliant_hold). The cancel left the driver on the stroke's last reference with its
# velocity feed-forward on: the damper pushing on down at the stroke's speed on pads the button holds, until the
# hold came. On the 8 presses since 2026-12-03 the result came 5-18 ms after the ceiling was read and the hold
# 7-50 ms after that (the flight files' ended_s, the console's CONTACT line). Item 21 of 2026-12-07: a faster stop
# at the touch. Where the driver does not take the hold (its gates, its answer) the stroke is cancelled as before,
# said in the record (info["stop"]). Off: the cancel, as flown to 2026-12-05
STOP_BY_HOLD = True
# ImpedanceGains.profile: the driver's named joint-impedance tunings,
# GAINS_SOFT / GAINS_MEDIUM / GAINS_STIFF (constants.py, with their Kq), or
# GAINS_CUSTOM with the spec's own kq / zeta / torque_limit (GAINS_RIGID)

# a gripper command in flight: knuckle-radian target, the knuckle at send, when
GripperHandle = namedtuple("GripperHandle", "target start t0")
# one /joint_states message as PlannerClient.joint_history keeps it: when it
# was heard (time.monotonic()), its header stamp (s, the driver's clock: when
# it was measured), and the arm's joints in order — positions, velocities and
# efforts, None where the message carried none
JointSample = namedtuple("JointSample", "t stamp q qd effort")


def _measured_at(s):
    """When the JointSample `s` was measured: its stamp, else (a message
    sent unstamped) when it was heard."""
    return s.stamp if s.stamp else s.t


def _speeds(samples, i):
    """Each joint's speed (rad/s) at samples[i]: its velocities, else its
    positions differenced, wrap-aware, over when it and the reading before
    it were measured; None where neither says."""
    s = samples[i]
    if s.qd is not None:
        return [abs(float(v)) for v in s.qd]
    if i == 0:
        return None
    dt = _measured_at(s) - _measured_at(samples[i - 1])
    if not dt > 0.0:
        return None
    from box_opening.geometry import ang_diff

    return [abs(ang_diff(a, b)) / dt for a, b in zip(s.q, samples[i - 1].q, strict=False)]


def still_for(samples, qd_max, gap_s, enough=None):
    """How long the newest of `samples` (JointSample, oldest first) have read
    the arm still, by when they were measured: from the first of the
    trailing run in which every reading has each joint under `qd_max`
    (_speeds) and was measured at most `gap_s` after the reading before it,
    to the newest. 0.0 when the newest is not still; the count stops once
    it reaches `enough`."""
    newest = first = None
    for i in range(len(samples) - 1, -1, -1):
        v = _speeds(samples, i)
        if v is None or not all(x < qd_max for x in v):
            break
        t = _measured_at(samples[i])
        if first is not None and not 0.0 <= first - t <= gap_s:
            break
        newest = t if newest is None else newest
        first = t
        if enough is not None and newest - first >= enough:
            break
    return 0.0 if newest is None else newest - first


def fill_gains(msg, spec):
    """Write gains `spec` into ImpedanceGains `msg`: a CustomGains as
    PROFILE_CUSTOM with its kq, zeta and torque_limit, a profile as its
    number."""
    if isinstance(spec, CustomGains):
        msg.profile = GAINS_CUSTOM
        msg.custom.kq = [float(v) for v in spec.kq]
        msg.custom.zeta = float(spec.zeta)
        msg.custom.torque_limit = [float(v) for v in spec.torque_limit]
    else:
        msg.profile = int(spec)


def _asked(abort):
    """Whether a Ctrl+C has been asked for (`abort`: an AbortFlag, or None)."""
    return abort is not None and abort.requested


def spin_until_done(node, future, timeout_s, abort=None):
    """Spin `node` until `future` resolves; None on timeout — or at once
    when `abort` has been requested, so a plan hosted inside an execution
    (see PlannerClient.execute while_running) cannot delay the cancel."""
    t0 = time.monotonic()
    while not future.done():
        if abort is not None and abort.requested:
            return None
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.monotonic() - t0 > timeout_s:
            return None
    return future.result()


def pose_goal_joints(xyz, quat_xyzw, start_joints):
    """The joints a pose goal from `start_joints` is planned to
    (PlannerClient._plan_pose_near): of the arm's own IK solutions for
    tool_frame at (xyz, quat_xyzw), the one quickest to fly to from the
    start (kinematics.ArmChain.nearest_solution), walked from there or else
    from the look above HOME — or None, where it finds none or the
    kinematics fail, and the pose goes to the planner as a pose. The
    reach-out asks first, to prove its press from these joints before the
    planner is asked for the look (tasks/reach_press.plan_reach); asked
    again with the same numbers the chain answers from its last answer
    (nearest_solution), so the plan request that follows is the one it
    always was."""
    if not start_joints:
        return None
    try:
        from box_opening.constants import HOME
        from box_opening.primitives.look import look_joints
        from box_opening.runtime.approach import _chain

        return _chain().nearest_solution(planner_branch(start_joints), xyz, quat_xyzw, seeds=(look_joints(HOME),))
    except Exception:  # a kinematics problem must never cost the plan
        return None


class PlannerClient:
    # a pending gripper setpoint is re-sent this often: the topic is
    # best-effort and latest-wins, so one lost message must not strand a
    # command, and re-sending the same absolute setpoint changes nothing
    GRIPPER_RESEND_S = 0.1
    # a gripper wait that never decides ends here, the arm standing all the while: the
    # slowest of 102 logged gripper legs took 0.716 s, a full 2F-85 stroke at speed 0.3 ~2.4 s
    GRIPPER_TIMEOUT_S = 4.0
    # two knuckle readings this far apart are a stream gap, never "settled": under
    # GripperWait.SETTLE_S (0.15), so a pause in the stream can never itself be
    # the stillness a stall is judged by (simulated with 2 % gaps: 45 of 400
    # closes judged done on a mid-motion reading at 0.2 s, 0 at 0.1 s)
    GRIPPER_STREAM_GAP_S = 0.1

    def __init__(self, node, abort=None, motion_enabled=False):
        self.node = node
        self._abort = abort  # AbortFlag when the CLI owns SIGINT (abort.py)
        # The motion latch, set only by --execute. The driver executes
        # whatever it receives and has no dry-run parameter, so this is the
        # software gate on arm AND gripper motion.
        self._armed = bool(motion_enabled)
        # the driver's word once a goal ended HALTED (the e-stop) or NOT_AUTHORIZED (control
        # lost), None until then: from then on nothing more is sent (REVIEW_RULES C5) — execute()
        # and gripper_send() raise abort.ArmHalted, prime_compliant() and release() send nothing
        self.halted = None
        self._base_frame = "base_link"  # overridden by cli_common/preflight from WorldStore
        self._q = None
        self._eff = None
        self._eff_at = 0.0  # monotonic stamp of the last joint_states message
        # the newest JOINT_HISTORY_N /joint_states messages, oldest first
        # (joint_history), appended under the lock by whichever thread
        # spins this node
        self._history = deque(maxlen=self.JOINT_HISTORY_N)
        self._history_lock = threading.Lock()
        # when each goal went to the driver (time.monotonic()), newest last:
        # what the arm does after an arrival stops being that arrival's
        # settle when the next goal goes out (goals_sent)
        self._sent_at = deque(maxlen=self.GOALS_KEPT)
        # the last execute call's info, filled as it runs: a Ctrl+C's
        # unwinding hands none back, and the runner keeps the stopped
        # motion's side file from this (runner._keep_aborted)
        self.last_execution = None
        # Set on first /joint_states message: 'joint_1..7' on bench,
        # 'arm_joint_1..7' on flatbot (nightly driver renders arm_mount URDF).
        self._active_joints = None
        # Fingertip TF frame names — match the URDF's link prefix.
        # Overridden to "arm_robotiq_*" on flatbot when joint prefix is detected.
        self._tip_frames = list(FINGERTIP_FRAMES)
        self._gripper_pos = None
        self._gripper_at = 0.0  # monotonic stamp of the last joint_states message that carried the knuckle
        self._gripper_target = None  # driver setpoint (0..1) re-sent while pending
        self.world_held = None  # the world the planner holds, as a leg names it (set_world)
        self.compliant = False  # joint impedance, nothing read stops a leg (execute); a run sets it
        # the ImpedanceGains spec a compliant goal that names none flies
        # (constants.COMPLIANT_RUN_GAINS, RIGID); the driver's own is MEDIUM
        self.compliant_gains = COMPLIANT_RUN_GAINS
        self._primer = None  # prime_compliant's goal, sent and never waited on
        # the last goal sent, as release() needs it: its control_mode and a
        # copy of its gains; whether a release has gone out since
        self._last_mode = None
        self._last_gains = None
        self._released = False
        self._release_goal = None  # release()'s goal, kept referenced, never waited on
        # the driver publishes /joint_states best-effort (SensorDataQoS): a
        # reliable subscription would match nothing and hear nothing
        node.create_subscription(JointState, "/joint_states", self._js_cb, qos_profile_sensor_data)
        # what the driver's diagnostics say of its link to the arm and its e-stop (driver.
        # driver_health_from): why a goal it refuses was refused, and readiness's check
        self._driver_health = None
        # ... and of its own speed scale (driver_speed_scale): the newest heard, None until one is
        self._speed_scale = None
        try:
            from diagnostic_msgs.msg import DiagnosticArray

            node.create_subscription(DiagnosticArray, driver.DIAGNOSTICS_TOPIC, self._diag_cb, 10)
        except ImportError:  # an install without diagnostic_msgs: nothing heard, nothing refused by it
            pass
        # the driver's contact monitor's residual (N·m a joint, 50 Hz, with contact_debug_topic on)
        # and its estimate of the force at the tool (/ee_state's wrench, arm_mount): logged per
        # execution and at the press's hold and the set-down (contact_window, ee_force)
        self._residual = deque(maxlen=self.RESIDUAL_KEEP)
        self._wrench = deque(maxlen=self.WRENCH_KEEP)
        self._contact_profile = None  # the profile this client last set (set_contact_profile)
        self._set_thresholds = None
        node.create_subscription(JointState, CONTACT_RESIDUAL_TOPIC, self._residual_cb, qos_profile_sensor_data)
        try:
            from rammp_arm_interfaces.msg import EeState

            node.create_subscription(EeState, EE_STATE_TOPIC, self._ee_cb, qos_profile_sensor_data)
        except ImportError:  # interfaces without EeState: no force logged
            pass
        self._plan_pose = ActionClient(node, PlanToPose, NODE_NAMESPACE + "/plan_to_pose")
        self._plan_joints = ActionClient(node, PlanToJoints, NODE_NAMESPACE + "/plan_to_joints")
        self._execute = ActionClient(node, ExecuteJointTrajectory, EXECUTE_ACTION)
        self._update_scene = node.create_client(UpdateScene, NODE_NAMESPACE + "/update_scene")
        # latest-wins, best-effort depth 1: the driver subscribes exactly so
        self._gripper_pub = node.create_publisher(
            GripperSetpoint,
            GRIPPER_SETPOINT_TOPIC,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        node.create_timer(self.GRIPPER_RESEND_S, self._publish_gripper)
        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, node)

    @property
    def joint_names(self):
        """The 7 arm joint names as seen in /joint_states.

        'joint_1..7' on bench; 'arm_joint_1..7' on flatbot with the nightly
        driver (which renders the URDF with arm_mount as root and prefixes
        every joint). Determined from the first /joint_states message; returns
        the bench default before any message arrives."""
        return self._active_joints if self._active_joints is not None else list(JOINTS)

    # -- state streams -----------------------------------------------------
    # What the arm does after the driver calls a goal arrived is read from
    # here (runner._note_settle). /joint_states runs 49 Hz on flatbot (the
    # driver's state_publish_divisor 2; 1 would be ~98 Hz), so 600 messages
    # are 6-12 s: an arrival's settle window (runner.SETTLE_WINDOW_S, 1.5 s)
    # is noted when the next goal goes out, the aim or the planning between.
    # Its stamp, not when it was heard, says when the arm was where it says:
    # the aim spins this node once a frame and the subscription keeps 5
    # (SensorDataQoS), so between frames messages wait, and some are dropped
    JOINT_HISTORY_N = 600
    GOALS_KEPT = 8

    def _js_cb(self, msg):
        if self._active_joints is None:
            if "arm_joint_1" in msg.name:
                self._active_joints = ["arm_joint_%d" % i for i in range(1, 8)]
                self._tip_frames = [
                    "arm_robotiq_85_left_finger_tip_link",
                    "arm_robotiq_85_right_finger_tip_link",
                ]
            elif "joint_1" in msg.name:
                self._active_joints = list(JOINTS)
            else:
                return  # no recognisable arm joints yet — wait
        idx = {n: i for i, n in enumerate(msg.name)}
        try:
            q = [float(msg.position[idx[n]]) for n in self._active_joints]
            eff = [float(msg.effort[idx[n]]) for n in self._active_joints] if len(msg.effort) == len(msg.name) else None
            qd = (
                [float(msg.velocity[idx[n]]) for n in self._active_joints]
                if len(msg.velocity) == len(msg.name)
                else None
            )
        except (KeyError, IndexError):
            return
        self._q = q
        self._eff = eff
        self._eff_at = time.monotonic()
        stamp = msg.header.stamp
        with self._history_lock:
            self._history.append(JointSample(self._eff_at, stamp.sec + 1e-9 * stamp.nanosec, q, qd, eff))
        for name in msg.name:
            if any(h in name for h in _GRIPPER_JOINT_HINTS):
                self._gripper_pos = float(msg.position[idx[name]])
                self._gripper_at = self._eff_at
                break

    def motion_enabled(self):
        """Whether this client may move the arm or the gripper (--execute)."""
        return self._armed

    def joints(self):
        t0 = time.monotonic()
        while self._q is None:
            rclpy.spin_once(self.node, timeout_sec=0.2)
            if time.monotonic() - t0 > 10:
                sys.exit(
                    "no /joint_states — is sheppy's `arm` node up, and does this "
                    "shell export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp?"
                )
        return list(self._q)

    def joint_history(self, since=None):
        """The /joint_states messages kept (JointSample, the newest
        JOINT_HISTORY_N), oldest first: a copy, only those heard at or after
        `since` (time.monotonic()) when it is given. Spins nothing, waits
        for nothing: what this node has heard is what there is."""
        lock = getattr(self, "_history_lock", None)
        if lock is None:
            return []
        with lock:
            kept = list(self._history)
        return kept if since is None else [s for s in kept if s.t >= since]

    def goals_sent(self):
        """When each of the last GOALS_KEPT goals went to the driver
        (time.monotonic()), oldest first: every execution, the hold that
        primes the joint impedance and the release."""
        return list(getattr(self, "_sent_at", ()))

    def _mark_sent(self):
        """A goal is about to go to the driver: when (goals_sent)."""
        sent = getattr(self, "_sent_at", None)
        if sent is not None:
            sent.append(time.monotonic())
        self._n_sent = getattr(self, "_n_sent", 0) + 1  # how many have gone (hold: a stop's hold still standing)

    # A guarded leg polls wrist_efforts() and trips on deviation from a
    # baseline. If the /joint_states subscription STALLS, self._eff keeps
    # its last value forever: the deviation stays flat, the guard can never
    # trip, and the existing "efforts lost" watchdog never fires either —
    # it only catches messages that arrive WITHOUT effort fields. Stale
    # readings must therefore read as no readings (review 2026-08-28).
    EFFORT_STALE_S = 0.5
    # A guarded stroke's own limit, with no grace on top: ten periods of
    # the ~49 Hz stream, which never went 83 ms without a message on the
    # flatbot (2026-10-21). 0.5 s plus a 1 s grace was 1.5 s flown blind,
    # ~126 mm of the depth touch's stroke (review 2026-10-22).
    GUARD_STALE_S = 0.2

    def wrist_efforts(self, max_age=None):
        if self._eff is None:
            return None
        if time.monotonic() - self._eff_at > (self.EFFORT_STALE_S if max_age is None else max_age):
            return None  # frozen stream: the guard has lost its senses
        return list(self._eff[3:])

    def settled_efforts(self, duration_s=0.15, settle_s=0.15, timeout_s=2.0):
        """(wrist efforts, joints), each averaged over `duration_s` of fresh
        /joint_states once `settle_s` has passed, or None: the arm at rest,
        read as a free-air reference (tasks/reach_press). The arm must be
        standing still — this only reads.

        0.15 s is ~7 messages at 49 Hz: at rest one message is within
        ~0.03 Nm, so the mean sits far below every threshold it feeds
        (STATIC_NM 0.75 and up) and the gravity model's own ~0.12 Nm
        residual. A longer window only holds the arm still (review
        2026-10-22: 0.30 s cost ~1.3 s a depth run for nothing measurable)."""
        effs, qs = [], []
        t0 = time.monotonic()
        last = None
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if time.monotonic() - t0 < settle_s:
                continue
            if self._eff is None or self._q is None or time.monotonic() - self._eff_at > self.EFFORT_STALE_S:
                continue
            if self._eff_at == last:
                continue
            last = self._eff_at
            effs.append(list(self._eff[3:]))
            qs.append(list(self._q))
            if time.monotonic() - t0 >= settle_s + duration_s and len(effs) >= 3:
                break
        if len(effs) < 3:
            return None
        # continuous joints are reported wrapped into (-pi, pi]: HOME's
        # joint_3 sits 4.6 mrad from the wrap, and a plain mean of readings
        # either side of it is a different arm (branches.py)
        from box_opening.geometry import ang_diff

        n = float(len(effs))
        q0 = qs[0]
        q = [q0[j] + sum(ang_diff(row[j], q0[j]) for row in qs) / n for j in range(len(q0))]
        return [sum(c) / n for c in zip(*effs, strict=False)], q

    # A camera read at rest, and a grip's close, wait here for the arm to
    # stand still (wait_still; the runner notes it, runner.wait_still).
    # "Arrived" is the driver's trajectory clock running out, and the
    # camera's own still test (perception/depth_source STILL_TRANS_M 4 mm,
    # STILL_ROT_RAD 0.02 between processed frames 75-90 ms apart) passes an
    # arm creeping 22-25 mm/s: on 2026-10-28 15:45 both looks arrived with
    # joint_2 45-47 mrad past their end and crept back at up to 0.12-0.13
    # rad/s, and at 16:23 the look's aim took its first two hits 0.32 and
    # 0.41 s in, the knob -7.2 and -5.5 mm above its lid where the two that
    # agreed after them read +1.1 and +0.7. On 15:45's /joint_states
    # (49 Hz) the arm at rest read at most 0.0032 rad/s on any joint in
    # RIGID at zeta 0.7 (50 s at HOME; at 1.0 unmeasured: the first run's
    # 'still' notes show it) and 0.0010 in POSITION (200 s), and the looks'
    # creep read over STILL_QD_RAD_S to +0.70 s. A settling joint turns
    # back through zero, one or two readings under it (the look's turn at
    # +0.07 s, the way homes' at +0.70-0.73), where STILL_HOLD_S takes five
    # in a row at 49 Hz: the looks passed at +0.81 s, the POSITION home at
    # +0.08 (+0.10 by positions). The looks' pass is the creep over, not
    # the arm at its last rest: joint_6 stopped between two swings, the
    # tool 1.2-1.5 mm from where it stood when the way in left (+1.4-1.6 s),
    # drifting back at up to 5 mm/s (joint_6 at up to 0.012-0.017 rad/s),
    # within 1 mm of it for good from +1.03-1.07 s — far inside the
    # camera's still test, and each frame's pose is TF's at its stamp.
    # Readings further apart than STILL_GAP_S make no one still stretch
    # (the aim spins this node once a frame, and between frames messages
    # are dropped): the arm swings at 0.7-1.1 Hz, its turns 0.45 s and more
    # apart. The way homes, 86-88 mm short when they ended, passed only at
    # +1.49-1.50 s: past STILL_TIMEOUT_S, and the wait carries on (no
    # camera reads there).
    STILL_QD_RAD_S = 0.02
    STILL_HOLD_S = 0.08
    STILL_GAP_S = 0.25
    STILL_TIMEOUT_S = 1.2

    def wait_still(self):
        """Wait, the arm at rest after a motion, until it stands still: every
        joint under STILL_QD_RAD_S in each /joint_states reading over
        STILL_HOLD_S (still_for), of those heard since the last goal went to
        the driver (goals_sent), the newest heard during this call — so a
        call right after another, nothing sent between, finds it still at
        once. Returns (s waited, timed out): after STILL_TIMEOUT_S it
        carries on, saying so in one line. Sends nothing and stops nothing:
        it spins this node while the arm settles (or the stream is
        silent), no more.

        No goal is in flight here, so a Ctrl+C raises at once
        (abort.sigint_handler); raised inside a subscription's take it
        surfaces as RuntimeError (press_demo._spin_detect), and goes on as
        the KeyboardInterrupt it is: the run ends as a Ctrl+C (exit 130),
        not a traceback."""
        t0 = time.monotonic()
        sent = self.goals_sent()
        since = sent[-1] if sent else None
        last = None
        while True:
            try:
                rclpy.spin_once(self.node, timeout_sec=0.02)
            except RuntimeError as e:
                if self._abort is not None and self._abort.requested:
                    raise KeyboardInterrupt from e
                raise
            waited = time.monotonic() - t0
            if self._eff_at != last:  # a new reading to judge
                last = self._eff_at
                kept = self.joint_history(since=since)
                if (
                    kept
                    and kept[-1].t > t0
                    and still_for(kept, self.STILL_QD_RAD_S, self.STILL_GAP_S, self.STILL_HOLD_S) >= self.STILL_HOLD_S
                ):
                    return waited, False
            if waited >= self.STILL_TIMEOUT_S:
                kept = self.joint_history(since=since)
                v = _speeds(kept, len(kept) - 1) if kept and kept[-1].t > t0 else None
                if v is None:
                    said = "no /joint_states reading says how fast it moves"
                else:
                    j = max(range(len(v)), key=lambda k: v[k])
                    said = "%s at %.3f rad/s at the last reading" % (self.joint_names[j], v[j])
                log.info("[client] the arm is not still after %.1f s (%s) — carrying on" % (waited, said))
                return waited, True

    def knuckle_after(self, after, timeout_s):
        """The knuckle from the first /joint_states message carrying it that
        arrived after `after` (a stamp this returned; None: one arriving from
        this call on), waiting up to `timeout_s` for it: (position, its
        arrival stamp), or None where none came. A new reading is told from
        an old one by the arrival of the message it came in (a message with
        the arm's joints and no knuckle is no reading of the fingers); the
        arm need not stand still. Sends nothing; an abort asked for raises
        KeyboardInterrupt, as a Ctrl+C here does (no goal is in flight)."""
        t0 = time.monotonic()
        since = t0 if after is None else float(after)
        while True:
            if self._abort is not None and self._abort.requested:
                raise KeyboardInterrupt
            if self._gripper_pos is not None and self._gripper_at > since:
                return float(self._gripper_pos), self._gripper_at
            left = float(timeout_s) - (time.monotonic() - t0)
            if left <= 0.0:
                return None
            try:
                rclpy.spin_once(self.node, timeout_sec=min(left, 0.02))
            except RuntimeError as e:
                if self._abort is not None and self._abort.requested:
                    raise KeyboardInterrupt from e
                raise

    def efforts_present(self):
        self.joints()  # ensure at least one message arrived
        return self._eff is not None

    # Callbacks already waiting in this node's queue (the cameras' frames)
    # are served before a guard calls the stream lost: a backlog here is not
    # a silent arm. Capped in time, so a stream that has really stopped is
    # still cancelled within GUARD_STALE_S and this.
    GUARD_DRAIN_S = 0.02

    def _fresh_joints(self, timeout_s=1.0, max_age=None):
        """The live joints while /joint_states is flowing — the newest sample
        served within `max_age` (default EFFORT_STALE_S) — else None: a start
        gate judged against a frozen sample is no gate."""
        age = self.EFFORT_STALE_S if max_age is None else float(max_age)
        t0 = time.monotonic()
        while True:
            if self._q is not None and time.monotonic() - self._eff_at <= age:
                return list(self._q)
            if time.monotonic() - t0 > timeout_s:
                return None
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def contact_xyz(self, timeout_s=0.25):
        """Where the FINGERTIPS are right now, from TF: the midpoint of the
        two finger-tip links, or None.

        Called the instant a guard trip lands, this is the arm measuring the
        surface it just touched with its own kinematics — no camera, no
        model constant. Unlike tool_frame these frames exist in the live
        tree, so the lookup resolves instead of stalling."""
        if getattr(self, "_tip_frames_missing", False):
            return None
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            try:
                pts = []
                for frame in self._tip_frames:
                    tf = self._tf.lookup_transform(self._base_frame, frame, Time())
                    tr = tf.transform.translation
                    pts.append([tr.x, tr.y, tr.z])
                return [sum(c) / len(pts) for c in zip(*pts, strict=False)]
            except Exception:
                rclpy.spin_once(self.node, timeout_sec=0.05)
        self._tip_frames_missing = True
        log.info("[client] no %s in TF — contact heights unavailable" % (self._tip_frames[0],))
        return None

    def planner_reachable(self, timeout_s=5.0):
        """True when both planner actions AND its update_scene service respond.

        Its services are advertised only once cuRobo has finished loading, so
        an action that answers before they do is not a planner that can plan
        yet."""
        return (
            self._plan_pose.wait_for_server(timeout_sec=timeout_s)
            and self._plan_joints.wait_for_server(timeout_sec=2.0)
            and self._update_scene.wait_for_service(timeout_sec=2.0)
        )

    def driver_reachable(self, timeout_s=5.0):
        """True when the driver's trajectory action responds."""
        return self._execute.wait_for_server(timeout_sec=timeout_s)

    def _diag_cb(self, msg):
        # on whichever thread spins this node; never raises (someone else's node publishes it)
        try:
            if any(str(st.name).endswith(driver.DIAG_NAMES) for st in msg.status):
                self._driver_health = driver.driver_health_from(msg, getattr(self, "_driver_health", None))
            scale = speed_scale_from(msg)
            if scale is not None:
                self._speed_scale = scale
        except Exception:  # noqa: BLE001
            pass

    # ~60 s of each: the longest execution of a run is under 10 s (FEEDBACK_KEEP's note)
    RESIDUAL_KEEP = 3000
    WRENCH_KEEP = 6000

    def _residual_cb(self, msg):
        try:
            self._residual.append((time.monotonic(), tuple(float(v) for v in msg.effort[:7])))
        except Exception:  # noqa: BLE001 -- a measurement only
            pass

    def _ee_cb(self, msg):
        try:
            f = msg.wrench.force
            self._wrench.append((time.monotonic(), float(f.x), float(f.y), float(f.z)))
        except Exception:  # noqa: BLE001 -- a measurement only
            pass

    def contact_window(self, t0, t1):
        """What the driver's contact monitor said of an execution heard from `t0` to `t1`
        (time.monotonic()): the residual's peak |r| a joint (N·m; with contact_debug_topic on),
        the thresholds and profile in force, its detection mode, and its would-be trips counted so
        far (cumulative, as its diagnostics last said: ~1 s behind). None where it said nothing."""
        out = {}
        rs = [r for t, r in list(getattr(self, "_residual", ())) if t0 is not None and t0 <= t <= t1]
        if rs:
            out["r_peak_nm"] = [round(max(abs(r[j]) for r in rs), 2) for j in range(len(rs[0]))]
            out["r_samples"] = len(rs)
        c = (getattr(self, "_driver_health", None) or {}).get("contact")
        if c:
            out.update(
                detection=c.get("detection"),
                profile=c.get("profile"),
                thresholds_nm=c.get("thresholds_nm"),
                would_trips=c.get("would_trips"),
            )
        return out or None

    def ee_newest_t(self):
        """When the newest /ee_state was heard (time.monotonic()), None before one was: whether the driver's
        estimate is new since a reading (depth_press.StrokeForce.read_between)."""
        w = getattr(self, "_wrench", None)
        try:
            return w[-1][0] if w else None
        except IndexError:  # emptied between the two looks: nothing heard
            return None

    def ee_force(self, since=None, span_s=None, until=None):
        """The driver's estimate of the force the world puts on the tool (/ee_state, arm_mount,
        N), over the samples heard since `since` (time.monotonic()) or in the last `span_s`, and
        no later than `until` where given: {"mean_n": [fx, fy, fz], "peak_up_n", "peak_n",
        "samples"}, or None. Pressing down, the world pushes up: fz > 0. A held payload reads as
        force too; NaN while the arm faults. Read from the newest back (the press's stroke polls
        it as it flies, depth_press.StrokeForce)."""
        now = time.monotonic()
        lo = since if since is not None else (now - float(span_s or 0.0))
        w = []
        for x in reversed(list(getattr(self, "_wrench", ()))):
            if x[0] < lo:
                break
            if (until is None or x[0] <= until) and all(math.isfinite(v) for v in x[1:]):
                w.append(x)
        if not w:
            return None
        f = np.array([x[1:] for x in w], float)
        return {
            "mean_n": [round(float(v), 1) for v in f.mean(axis=0)],
            "peak_up_n": round(float(f[:, 2].max()), 1),
            "peak_n": round(float(np.linalg.norm(f, axis=1).max()), 1),
            "samples": len(w),
        }

    def set_contact_profile(self, name, timeout_s=1.0):
        """The driver's contact thresholds to the profile `name` (driver.CONTACT_PROFILES), where
        its contact monitor enforces (its diagnostics say so) and the profile is not already this
        client's; a no-op otherwise (observe stops nothing, off has no monitor). (accepted, what
        the driver said), or None where nothing was asked."""
        c = (getattr(self, "_driver_health", None) or {}).get("contact") or {}
        if c.get("detection") != "enforce" or name == getattr(self, "_contact_profile", None):
            return None
        try:
            from rammp_arm_interfaces.srv import SetContactThresholds
        except ImportError:
            return False, "these interfaces have no SetContactThresholds (rammp_arm_interfaces < 2.0)"
        if getattr(self, "_set_thresholds", None) is None:
            self._set_thresholds = self.node.create_client(SetContactThresholds, CONTACT_THRESHOLDS_SERVICE)
        if not self._set_thresholds.wait_for_service(timeout_sec=timeout_s):
            return False, "%s does not answer" % CONTACT_THRESHOLDS_SERVICE
        req = SetContactThresholds.Request()
        req.profile = driver.CONTACT_PROFILES[name]
        got = spin_until_done(self.node, self._set_thresholds.call_async(req), timeout_s)
        if got is None:
            return False, "%s did not answer in %.1f s" % (CONTACT_THRESHOLDS_SERVICE, timeout_s)
        if got.accepted:
            self._contact_profile = name
        return bool(got.accepted), str(got.message or "")

    def driver_enforces(self):
        """Whether the driver's contact monitor stops the arm (its diagnostics' "Contact detection" says
        enforce): False where it observes (gen_1_5 today), is off, or has said nothing."""
        c = (getattr(self, "_driver_health", None) or {}).get("contact") or {}
        return c.get("detection") == "enforce"

    def _touch_thresholds_ask(self, thresholds, timeout_s=0.2):
        """Ask the driver for the custom contact thresholds `thresholds` (N·m, 7; driver.touch_thresholds)
        without waiting for its answer: (the call's future, None), or (None, why not). This client's profile
        is "custom" from then on (set_contact_profile sets any named one again)."""
        try:
            from rammp_arm_interfaces.srv import SetContactThresholds
        except ImportError:
            return None, "these interfaces have no SetContactThresholds (rammp_arm_interfaces < 2.0)"
        if getattr(self, "_set_thresholds", None) is None:
            self._set_thresholds = self.node.create_client(SetContactThresholds, CONTACT_THRESHOLDS_SERVICE)
        if not self._set_thresholds.wait_for_service(timeout_sec=timeout_s):
            return None, "%s does not answer" % CONTACT_THRESHOLDS_SERVICE
        req = SetContactThresholds.Request()
        req.profile = driver.CONTACT_PROFILE_CUSTOM
        req.custom = [float(v) for v in thresholds]
        self._contact_profile = "custom"
        return self._set_thresholds.call_async(req), None

    def clear_contact_latch(self, timeout_s=1.0):
        """Clear the driver's latched contact stop (driver.CLEAR_FAULTS_SERVICE): (cleared, the driver's
        words or why not). Only after a stop the run asked for (execute's touch under its own thresholds)."""
        try:
            from std_srvs.srv import Trigger
        except ImportError:
            return False, "no std_srvs here"
        if getattr(self, "_clear_faults", None) is None:
            self._clear_faults = self.node.create_client(Trigger, driver.CLEAR_FAULTS_SERVICE)
        if not self._clear_faults.wait_for_service(timeout_sec=timeout_s):
            return False, "%s does not answer" % driver.CLEAR_FAULTS_SERVICE
        got = spin_until_done(self.node, self._clear_faults.call_async(Trigger.Request()), timeout_s)
        if got is None:
            return False, "%s did not answer in %.1f s" % (driver.CLEAR_FAULTS_SERVICE, timeout_s)
        if got.success:
            c = (getattr(self, "_driver_health", None) or {}).get("contact")
            if c is not None and c.get("phase") == "latched":
                c["phase"] = "cleared"  # its diagnostics (~1 s behind) still say latched: no refusal on that
        return bool(got.success), str(got.message or "")

    def driver_health(self, timeout_s=0.0):
        """What the driver's diagnostics said last of its link to the arm and its e-stop
        (driver.driver_health_from), waiting up to `timeout_s` for the link's word: each status
        comes in a message of its own (about once a second each), the e-stop's maybe first.
        None where none came."""
        t0 = time.monotonic()
        while not (getattr(self, "_driver_health", None) or {}).get("link_state") and time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        return getattr(self, "_driver_health", None)

    def driver_speed_scale(self, timeout_s=0.0):
        """The arm driver's applied speed scale as its diagnostics last said it (speed_scale_from), waiting up to
        `timeout_s` for its first word (once a second, in a message of its own); None where none came. Every
        trajectory the driver plays runs at it (the smaller of a goal's own speed_scale, which box opening leaves
        at 1.0, and this)."""
        t0 = time.monotonic()
        while getattr(self, "_speed_scale", None) is None and time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        return getattr(self, "_speed_scale", None)

    def tf_ready(self, target, source, timeout_s=2.0):
        """True once TF can give `target` <- `source` (the latest): the arm's
        TF comes from robot_state_publisher in sheppy's box_opening node."""
        from rclpy.time import Time

        t0 = time.monotonic()
        while True:
            if self._tf.can_transform(target, source, Time()):
                return True
            if time.monotonic() - t0 > timeout_s:
                return False
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def tf_lookup(self, target, source, timeout_s=2.0):
        """(xyz, quat_xyzw) of frame `source` in frame `target` as TF has it now (the latest), or None where
        TF cannot give it within `timeout_s`: what preflight puts beside the mounted robot config's fixed
        mounts (tasks/preflight.mount_rows)."""
        from rclpy.time import Time

        if not self.tf_ready(target, source, timeout_s):
            return None
        try:
            t = self._tf.lookup_transform(target, source, Time()).transform
        except Exception:  # noqa: BLE001 - it could a moment ago: no answer is an answer
            return None
        tr, r = t.translation, t.rotation
        return [float(tr.x), float(tr.y), float(tr.z)], [float(r.x), float(r.y), float(r.z), float(r.w)]

    # Programs that move this arm on their own: one of these running beside a
    # mission is two controllers on one arm.
    OTHER_ARM_CLIENTS = ("rammp_adl_runtime",)

    def other_arm_clients(self):
        """The OTHER_ARM_CLIENTS on the ROS graph now."""
        return sorted({n for n, _ns in self.node.get_node_names_and_namespaces() if n in self.OTHER_ARM_CLIENTS})

    # -- planning ----------------------------------------------------------
    # The planner plans one goal at a time and turns any other away at once,
    # unplanned: "planner busy — one plan at a time" (planner_node.py
    # _finish_plan, which leaves no line of it in its own log). Teleop's
    # home, the microwave engine and the driver's GoTo actions plan on the
    # same node, 0.14-0.34 s a plan on 2026-10-28 (p10-p90 of 72): a goal
    # that lands in one of theirs is asked again, BUSY_RETRIES times
    # BUSY_WAIT_S apart, before it fails as it always did.
    BUSY_RETRIES = 2
    BUSY_WAIT_S = 0.2
    # how many times a goal was asked again for a busy planner, in all: the
    # run record keeps the ones made while a leg was planned (plan_record's
    # busy_retries), so collisions with the other planners' goals are
    # counted, not read off console lines (0 of 96 plans on 10-28)
    busy_retries = 0

    # A plan's END is checked against what was asked before anything uses
    # it: the arm flies what comes back, and the leg after it starts there
    # (core._plan_motion's goal_joints). A joint plan ends ON its goal — the
    # native solve to ~5e-7 rad (rammp-curobo CLAUDE.md, 2026-08-11; its
    # smoke test bounds it at 1e-3). Where that solve fails, PlanToJoints
    # falls back to planning to the goal's FK pose (3 of 72 plans on
    # 2026-10-28, 13:32-13:34: TRAJOPT_FAIL on joint goals from a client
    # the planner report never identified): the same tool to cuRobo's
    # 5 mm / 5.7 deg, through whatever joints its IK finds, another elbow
    # or wrist among them, said only in goal_mismatch_rad, which nothing
    # here read. cuRobo v0.7.8's finetune can also hand back the previous
    # solve's plan as a success (rammp-curobo #37: 3-7 of 200 in its
    # probe), which the start gate catches only when the two starts differ.
    # 0.01 rad is ten times that smoke test's bound and at most 10.2 mm at
    # the tool (one joint off, 2000 postures on flatbot's URDF, offline
    # 2026-10-28).
    PLAN_END_RAD = 0.01
    # A pose plan meets cuRobo's own success test: the tool within
    # position_threshold 0.005 m and rotation_threshold 0.05 of its pose
    # (motion_gen.py's defaults, which the rammp config leaves alone) — the
    # error quaternion's vector part, sin(turn/2) < 0.05, 5.73 deg, as the
    # planner's own planner.py and PlanToPose.action read it. The arm's FK
    # here agrees with the planner's to 0.01 mm, so a plan that met the
    # test for THIS pose is inside these, and one outside them met it for
    # some other.
    PLAN_END_M = 0.006
    PLAN_END_DEG = 6.0

    # Every plan this client refused (_refuse), oldest first, a tuple that
    # each refusal adds one to. The run record keeps the ones made while a
    # leg was planned (core._plan_motion, Runner._replan_group): a refused
    # joint plan the pose plan then stood in for leaves no other trace.
    refusals = ()

    def _refuse(self, res, why):
        """planner.refuse(res, why): the failed plan a caller gets in place
        of `res`, its message kept in `refusals`."""
        out = planner.refuse(res, why)
        self.refusals += (out.message,)
        return out

    def _call(self, client, goal, timeout_s=120.0):
        """The planner's result for `goal` (None: not taken, or no answer in
        `timeout_s`), asked again while the planner answers that it is busy
        with another plan (BUSY_RETRIES): then its last answer, a failed
        plan as before. A Ctrl+C ends the wait at once."""
        if not client.wait_for_server(timeout_sec=5.0):
            sys.exit("planner not reachable — is sheppy's `planner` node up?")
        res = self._ask(client, goal, timeout_s)
        for n in range(1, self.BUSY_RETRIES + 1):
            if not planner.busy(res):
                break
            log.info(
                "[client] planner busy (another goal is planning) — asking again in %.1f s (%d/%d)"
                % (self.BUSY_WAIT_S, n, self.BUSY_RETRIES)
            )
            if not self._spin_for(self.BUSY_WAIT_S):
                break  # aborted: the busy answer stands, a failed plan
            self.busy_retries += 1
            res = self._ask(client, goal, timeout_s)
        return res

    def _ask(self, client, goal, timeout_s):
        """One round trip of `goal` to the planner action `client`."""
        send = spin_until_done(self.node, client.send_goal_async(goal), 10.0, abort=self._abort)
        if send is None or not send.accepted:
            return None
        wrapped = spin_until_done(self.node, send.get_result_async(), timeout_s, abort=self._abort)
        return None if wrapped is None else wrapped.result

    def _spin_for(self, seconds):
        """Serve this node for `seconds` — a plan hosted inside an execution
        (execute's while_running) keeps its feedback flowing — or False at
        once when an abort is requested."""
        t_end = time.monotonic() + float(seconds)
        while True:
            if self._abort is not None and self._abort.requested:
                return False
            left = t_end - time.monotonic()
            if left <= 0.0:
                return True
            rclpy.spin_once(self.node, timeout_sec=min(left, 0.05))

    def plan_to_pose(self, xyz, quat_xyzw, start_joints, approach_offset_m=0.0):
        """>0 approach_offset_m: arrive from a waypoint that far straight above
        the goal — a diagonal descent touches a surface before its lateral
        convergence finishes (edge presses, field 2026-09-01). The v1.0.0
        planner cannot constrain that, so it is two plans flown as one
        trajectory (runtime/approach.py)."""
        return plan_with_vertical_approach(self._plan_pose_near, xyz, quat_xyzw, start_joints, float(approach_offset_m))

    def _plan_pose_near(self, xyz, quat_xyzw, start_joints):
        """A pose goal planned as a JOINT goal: the IK solution quickest to
        fly to from the start (kinematics.ArmChain.nearest_solution), so the
        planner cannot pick a far one of the redundant arm's solutions —
        handed the pose, it turned the wrist 3.2-3.6 rad on some plans (a
        4.7 s approach to a box on the left, bench 2026-09-25). The planner
        still plans and collision-checks the path; when no solution is found
        or its plan fails, the pose goes to it as before."""
        q_goal = pose_goal_joints(xyz, quat_xyzw, start_joints)
        if q_goal is not None:
            res = self.plan_to_joints(q_goal, start_joints)
            if res is not None and res.success:
                return res
        return self._no_long_way(self._plan_pose_once(xyz, quat_xyzw, start_joints), start_joints)

    # A plan is re-planned when an equivalent end is at least this much quicker
    # to fly to: a continuous joint the long way round is up to ~5 s of it.
    QUICKER_BY_S = 0.3

    def _no_long_way(self, res, start_joints):
        """The planner's own pose plan — flown when no quicker solution was
        found up front (the table's far edge) — unless it ends somewhere the
        same tool pose is quicker to reach: a continuous joint turned the long
        way round, or the wrist folded the far way (kinematics.equivalents).
        Then it is re-planned to that end (plan_to_joints); the original stands
        if that plan fails. The arm does not turn a joint round when it does
        not need to (owner, 2026-09-25).

        Except a plan the planner itself says goes the long way round
        (planner.LONG_WAY_ROUND): its own replan onto the start's branch
        failed, and it handed the winding plan back as a success (15:56:05
        2026-10-28, 4.38 s). That one is never flown as it is: it is
        re-planned to the quickest end whatever that saves, and refused when
        no end is found, there is no chain to find one by, or that plan
        fails too."""
        if res is None or not res.success or not start_joints or res.trajectory is None or not res.trajectory.points:
            return res
        wound = planner.long_way(res)
        try:
            from box_opening.runtime.approach import _chain

            start = planner_branch(start_joints)
            end = [float(v) for v in res.trajectory.points[-1].positions]
            alts = _chain().equivalents(start, end)
        except Exception as e:  # noqa: BLE001 - a kinematics problem never costs a plan the planner did not flag
            return (
                self._refuse(
                    res,
                    "the plan goes the long way round, and there are no kinematics to find the "
                    "short way by (%s) — not flown" % e,
                )
                if wound
                else res
            )
        if not alts:
            return (
                self._refuse(
                    res, "the plan goes the long way round, and no other way to its end was found — " "not flown"
                )
                if wound
                else res
            )
        best = min(alts, key=lambda q: joint_time(start, q))
        if not wound and joint_time(start, best) > joint_time(start, end) - self.QUICKER_BY_S:
            return res
        better = self.plan_to_joints(best, start_joints)
        if better is not None and better.success:
            return better
        if wound:
            return self._refuse(
                res,
                "the plan goes the long way round, and its re-plan the short way failed (%s) — "
                "not flown" % getattr(better, "message", "no answer"),
            )
        return res

    def _planner_pose(self, xyz, quat_xyzw):
        """The pose to hand the planner for box opening's tool frame at (xyz, quat_xyzw): its ee_link's
        (kinematics.ArmChain.planner_pose). The planner plans the description's own tool frame, which a
        description with the sensor puck has 14 mm further along the hand than the frame every height
        here was tuned in; where the two are one frame, or the chain is a stand-in that knows no other,
        the pose as it is. Raises where there is no chain at all: nothing says where the planner's frame
        is then."""
        from box_opening.runtime.approach import _chain

        step = getattr(_chain(), "planner_pose", None)
        return (xyz, quat_xyzw) if step is None else step(xyz, quat_xyzw)

    def _plan_pose_once(self, xyz, quat_xyzw, start_joints):
        # the planner's frame from here on: asked there, and its plan's end judged there (_checked_pose)
        try:
            xyz, quat_xyzw = self._planner_pose(xyz, quat_xyzw)
        except Exception as e:  # noqa: BLE001 - whatever keeps the chain from being had: the pose is not sent
            # (it went as it was, and nothing checked its plan's end: on a description with the sensor puck a
            # pose 14 mm short along the hand, flown as planned)
            return self._refuse(
                None,
                "no arm chain to hand the planner this pose by (%s): its tool frame may not be box opening's, "
                "and the plan's end could not be checked — the pose goal is not sent" % e,
            )
        g = PlanToPose.Goal()
        g.target.position.x, g.target.position.y, g.target.position.z = (float(v) for v in xyz)
        (
            g.target.orientation.x,
            g.target.orientation.y,
            g.target.orientation.z,
            g.target.orientation.w,
        ) = (float(v) for v in quat_xyzw)
        # on HOME's side of the wrap: the planner plans between the numbers
        # it is given, and a start written the other way round is a full turn
        g.start_joints = planner_branch(start_joints) if start_joints else []
        return self._checked_pose(self._call(self._plan_pose, g), xyz, quat_xyzw)

    def _checked_pose(self, res, xyz, quat_xyzw):
        """`res`, the planner's plan to the pose (xyz, quat_xyzw) of ITS
        tool frame (the description's, _planner_pose), when it ends there:
        within PLAN_END_M and PLAN_END_DEG by the arm's own FK of that
        frame, which every plan that met cuRobo's success test for this pose
        does. One that ends further off is another goal's plan, and refused,
        as is one with no finite end to measure. With no chain to measure
        by, it goes on as it always did (a kinematics problem never costs
        the plan); how far off it ends is in the run record
        (planner.plan_record)."""
        if res is None or not getattr(res, "success", False):
            return res
        if planner.plan_end(getattr(res, "trajectory", None)) is None:
            return self._refuse(res, "the plan has no finite end to check against its pose — not flown")
        err = planner.pose_end_error(res.trajectory, xyz, quat_xyzw, planner_frame=True)
        if err is None:
            return res
        off, turn = err
        if off > self.PLAN_END_M or math.degrees(turn) > self.PLAN_END_DEG:
            return self._refuse(
                res,
                "the plan ends %.2f mm and %.2f deg from its pose, past cuRobo's own success "
                "test (5 mm, 5.7 deg) — another goal's plan; not flown" % (1000.0 * off, math.degrees(turn)),
            )
        return res

    def plan_to_joints(self, q7, start_joints):
        """A joint goal, each continuous joint taken the short way round from
        the start (branches.nearest_branch): the same arm configuration,
        never a winding. The planner does this for itself since 1.0.0
        (_nearest_branch); done here too, it does not depend on that.

        The plan comes back only if it ends at `q7` (_checked_joints)."""
        start = planner_branch(start_joints) if start_joints else None
        goal = nearest_branch(q7, start) if start is not None else [float(v) for v in q7]
        g = PlanToJoints.Goal(target_joints=goal)
        g.start_joints = start or []  # on HOME's side of the wrap (plan_to_pose)
        return self._checked_joints(self._call(self._plan_joints, g), q7)

    def _checked_joints(self, res, q7):
        """`res`, the planner's plan to the joints `q7`, when it ends there:
        every joint within PLAN_END_RAD, each continuous joint the short way
        round — the goal went out on the start's branch, a whole turn from
        `q7` where that is the short way. A plan that ends elsewhere (the
        FK-pose fallback's other arm, a previous goal's plan) is refused, as
        is one with no finite end to measure, and one the planner says goes
        the long way round: the goal it was sent already was the short way,
        so the long way is all its fallback found. The planner's
        goal_mismatch_rad is reported with it, not judged: the same gap
        measured without the wrap (rammp-curobo's planner.py,
        np.abs(final - q_goal).max()), it reads 6.28 for a joint a turn
        from its goal."""
        if res is None or not getattr(res, "success", False):
            return res
        rad, j = planner.joint_end_error(getattr(res, "trajectory", None), q7)
        if rad is None:
            return self._refuse(res, "the plan has no finite end to check against its joint goal — not flown")
        if rad > self.PLAN_END_RAD:
            mismatch = planner.finite(getattr(res, "goal_mismatch_rad", None))
            return self._refuse(
                res,
                "the plan ends %.4f rad from its joint goal (joint %d%s) — the planner's "
                "FK-pose fallback, another arm at the same tool pose, or another goal's plan; "
                "not flown" % (rad, j + 1, "" if mismatch is None else "; goal_mismatch_rad %.4f" % mismatch),
            )
        if planner.long_way(res):
            return self._refuse(
                res, "the plan goes the long way round, where its goal went out the short way — " "not flown"
            )
        return res

    # -- execution ---------------------------------------------------------
    def _cancel_confirm(self, send, result_future):
        """Ctrl+C path: cancel on a live context and report what the driver
        actually confirmed — never claim a stop that wasn't answered."""
        spin_until_done(self.node, send.cancel_goal_async(), 5.0)
        wrapped = spin_until_done(self.node, result_future, 10.0)
        if wrapped is not None:
            log.info("\nCtrl+C — cancel delivered; the driver stops and holds")
        else:
            log.info("\nCtrl+C — cancel sent; no result confirmation in 10 s — " "check the arm")

    # a cancel the driver took: it stopped the goal, or the goal had
    # already ended (within the cancel's latency of the request)
    _CANCEL_TAKEN = (CancelGoal.Response.ERROR_NONE, CancelGoal.Response.ERROR_GOAL_TERMINATED)

    def _stop_confirmed(self, send, result_future, cancel_s=3.0, result_s=10.0):
        """Cancel a goal in flight and say whether the driver confirmed the
        stop: the result arrived, and either it reads CANCELED or the cancel
        was taken. A SUCCESSFUL result after a cancel nobody took is a
        stroke flown to its end past the request — not a stop."""
        cresp = spin_until_done(self.node, send.cancel_goal_async(), cancel_s)
        wrapped = spin_until_done(self.node, result_future, result_s)
        if wrapped is None:
            return False
        if getattr(wrapped, "status", None) == GoalStatus.STATUS_CANCELED:
            return True
        return getattr(cresp, "return_code", None) in self._CANCEL_TAKEN

    # prime_compliant's hold: two points at the arm's joints, the first past
    # t=0 (check_like_executor refuses a first point at 0), the last 50 ms
    # in. It is done ~0.3 s after it is sent (mode_settle_s 0.25 s, then
    # 0.05). The reach-out's look goes out ~0.5 s after it: the look's plan
    # (0.34 s at 15:34 and 16:23 2026-10-27), the compliant proof's slide and
    # way down (0.09-0.16 s for those two boxes, timed offline on flatbot's
    # URDF), then 48 ms from the plan's note to the look (16:23). So the hold
    # never holds the look back; a 0.75 s one would keep it waiting ~0.5 s.
    # The next goal must not reach the driver before the hold is over: the
    # v2.0.0 driver refuses a goal queued behind a running one (#84), where
    # the driver this was written for promoted it (constants.AIR_SWITCH_S)
    PRIME_TIMES_S = (0.02, 0.05)

    def prime_compliant(self, q=None):
        """Put the driver in its joint impedance now, holding the arm where it
        stands, so the first compliant goal after a POSITION one neither waits
        for the switch nor starts on a half-faded spring. True when the hold
        went out.

        A goal in another control_mode than the one the driver runs waits
        mode_settle_s (0.25 s) before it is submitted, and on entry the mode
        fades its spring, its damper and its M·qdd feedforward in over
        gain_ramp_s (0.5 s then; 0.1 s in the v2.0.0 driver the arm runs since
        2026-12-03, the fade from the switch on, inside the settle), whether
        or not a trajectory runs (kinova-gen3-driver supervisor.cpp,
        joint_impedance_mode.cpp on_enter and compute). Flatbot 2026-10-27
        16:23: the look, that run's first compliant goal, took 1.857 s
        against its 1.60 s preview, and no compliant leg after it ran more
        than 3 ms over its own (15:34's position look: 1.451 s against 1.45).
        Sent while the reach is planned, the hold has paid both by the time
        the look goes out. After it the mode holds its last point. A goal
        sent while the hold still runs is refused by the v2.0.0 driver
        ("queueing is disabled", #84; the driver of 10-27 queued it and
        promoted it gaplessly): the next goal goes out once the hold is over,
        ~0.3 s after it was sent (the look ~0.5 s after it, the stroke after
        the free air in position constants.AIR_SWITCH_S after it).

        Sent only by an armed, compliant client with no abort requested,
        under its compliant_gains, from a fresh /joint_states sample
        (GUARD_STALE_S) and through the gates every goal passes
        (driver.refusal): it holds `q`, the read the caller's plan starts
        from, else that sample. Nothing waits for the goal's acceptance or
        its result: the planning that follows spins the node, and the next
        execute() waits on its own goal only."""
        if not self._armed or not bool(getattr(self, "compliant", False)) or getattr(self, "halted", None):
            return False
        if self._abort is not None and self._abort.requested:
            return False
        live = self._fresh_joints(max_age=self.GUARD_STALE_S)
        if live is None:
            return False
        held = list(live) if q is None else [float(v) for v in q]
        hold = JointTrajectory()
        hold.joint_names = list(self.joint_names)
        for t in self.PRIME_TIMES_S:
            p = JointTrajectoryPoint()
            p.positions = list(held)
            p.velocities = [0.0] * len(held)
            p.accelerations = [0.0] * len(held)
            set_stamp(p.time_from_start, t)
            hold.points.append(p)
        if driver.refusal(hold, live, JOINT_VMAX):
            return False
        if not self._execute.wait_for_server(timeout_sec=0.2):
            return False
        goal = ExecuteJointTrajectory.Goal()
        goal.trajectory = hold
        goal.control_mode = IMPEDANCE
        fill_gains(goal.gains, getattr(self, "compliant_gains", COMPLIANT_RUN_GAINS))
        goal.preemption = QUEUE
        goal.sender_id = "box_opening"
        self._note_sent(goal)
        self._primer = self._execute.send_goal_async(goal)  # kept referenced; never waited on
        return True

    def _note_sent(self, goal):
        """Keep what release() needs of `goal`, about to be sent: its
        control_mode and a copy of its gains. Nothing has let it go yet.
        And when it went (goals_sent)."""
        self._last_mode = int(goal.control_mode)
        self._last_gains = copy.deepcopy(goal.gains)
        self._released = False
        self._mark_sent()

    # release()'s hold: as prime_compliant's, two points at the arm's joints,
    # the first past t=0 (check_like_executor refuses a first point at 0)
    RELEASE_TIMES_S = (0.02, 0.05)

    def release(self):
        """Let the joint spring go: the driver's impedance reference moved to
        where the arm stands, at rest, so it pushes on nothing. True when the
        driver took it.

        A cancel resets the driver's executor and writes no target: its
        joint impedance goes on commanding the last reference it was given,
        with that target's velocity and acceleration feed-forward
        (kinova-gen3-driver 94736cd, supervisor.cpp's cancel and
        joint_impedance_mode.cpp's compute). Nothing there lets go by
        itself: the mode has no watchdog (cmd_timeout_s 0), arbitration is
        disabled, and only a halt (the e-stop) holds the measured joints.
        So a compliant press stopped on the button pushes on into the box
        toward its reference 27-72 mm below the button's top (the pink box's
        12 mm travel and COMPLIANT_OVERSHOOT_M) for as long as the driver
        runs, and a goal cancelled at speed overshoots: the damper's stale
        velocity alone stands joint 1 2·zeta·sqrt(M/Kq) past the reference
        per rad/s it was moving at, 0.085 rad elbow up under MEDIUM (Kq 80,
        zeta 0.5, M 0.573 kg·m²; 0.084 under STIFF), centimetres at the hand.

        Sent only by an armed client after an IMPEDANCE goal that no release
        has followed, from a fresh /joint_states sample (GUARD_STALE_S): a
        stale one would pull the arm back to where it was. Not gated by the
        abort flag, which a Ctrl+C has already set: this moves nothing, it
        only replaces the reference. LATEST_WINS: a goal whose cancel did
        not land is displaced at once, where a queued release would be
        promoted after it and pull the arm back to this snapshot. Under the
        last goal's own gains: without them the driver's session default,
        MEDIUM, would take over from RIGID and sag 5-7x as far."""
        if not self._armed or getattr(self, "_last_mode", None) != IMPEDANCE or getattr(self, "_released", False):
            return False
        if getattr(self, "halted", None):
            # the halt holds the measured joints itself, and nothing more goes to a driver that
            # halted or took control away (REVIEW_RULES C5)
            log.info("[client] not released: the driver halted (%s) — nothing more is sent" % self.halted)
            return False
        try:
            live = self._fresh_joints(max_age=self.GUARD_STALE_S)
            if live is None:
                log.info(
                    "[client] no fresh /joint_states: not released — the joint spring still pulls toward the "
                    "reference it was stopped at; check the arm"
                )
                return False
            send, why = self._send_hold(live, live)
        except Exception as e:  # noqa: BLE001 - a release must never cost the unwinding it rides on
            log.info("[client] not released (%s) — check the arm" % e)
            return False
        if send is None:
            log.info("[client] not released%s — check the arm" % why)
            return False
        self._release_goal = send
        self._released = True
        log.info("[client] released: the joint spring now holds where the arm stands")
        return True

    def hold(self, q):
        """Hold the joint spring's reference at the joints `q`, at rest: the driver's impedance reference
        put there with no velocity or acceleration feed-forward, the spring still loaded toward it (not
        let go: a release after it still lets go). True when the driver took it.

        After a cancel the driver goes on commanding the cancelled goal's last reference with that
        target's velocity and acceleration feed-forward (release's note; kinova-gen3-driver
        supervisor.cpp's cancel, joint_impedance_mode.cpp's compute): on an arm held still, its damper
        goes on pushing toward where the goal was going, Dq x the commanded speed, for as long as the
        driver runs. A compliant leg stopped on purpose where its reference pushes as hard as it should
        (the press's stroke stopped at the touch's force: depth_press.compliant_hold) is held so, where it
        was stopped — where release would take the press off.

        Sent as release is (_send_hold: LATEST_WINS, the last goal's own gains, the start gate from a
        fresh /joint_states sample: `q` within START_GATE_RAD of it), only by an armed client after an
        IMPEDANCE goal, never to a driver that halted, nor with an abort requested (the run lets go
        then). Where the stroke's own stop already holds the arm at `q` (execute's hold in place of the
        cancel, STOP_BY_HOLD) and no goal went out since, nothing is sent: True."""
        if not self._armed or getattr(self, "_last_mode", None) != IMPEDANCE:
            return False
        if getattr(self, "halted", None) or (self._abort is not None and self._abort.requested):
            return False
        held = getattr(self, "_held_at_stop", None)
        if held is not None and held[1] == getattr(self, "_n_sent", 0) and np.allclose(held[0], q, rtol=0.0, atol=1e-9):
            return True  # the stroke's stop already holds the arm there (execute, STOP_BY_HOLD): nothing sent since
        try:
            live = self._fresh_joints(max_age=self.GUARD_STALE_S)
            if live is None:
                log.info("[client] no fresh /joint_states: not held — check the arm")
                return False
            send, why = self._send_hold(q, live)
        except Exception as e:  # noqa: BLE001 - said; the caller lets go
            log.info("[client] not held (%s) — check the arm" % e)
            return False
        if send is None:
            log.info("[client] not held%s — check the arm" % why)
            return False
        self._hold_goal = send
        self._released = False  # the spring still pushes toward `q`: a release after it lets go
        return True

    def _send_hold(self, q, live):
        """A hold at the joints `q` at rest (RELEASE_TIMES_S's two points, no velocity, no
        acceleration), sent LATEST_WINS under the last goal's own gains through the gates every goal
        passes from the `live` joints (driver.refusal), the driver's acceptance waited for (2 s), no
        abort asked (after a Ctrl+C the flag is already set). Returns (its goal handle, None), or
        (None, why not, as the console's line goes on after "not released" or "not held"). Raises
        what the send raises."""
        hold = JointTrajectory()
        hold.joint_names = list(self.joint_names)
        for t in self.RELEASE_TIMES_S:
            p = JointTrajectoryPoint()
            p.positions = [float(v) for v in q]
            p.velocities = [0.0] * len(p.positions)
            p.accelerations = [0.0] * len(p.positions)
            set_stamp(p.time_from_start, t)
            hold.points.append(p)
        why = driver.refusal(hold, live, JOINT_VMAX)
        if why:
            return None, " (%s)" % why
        if not self._execute.wait_for_server(timeout_sec=0.5):
            return None, ": execute_joint_trajectory does not answer"
        goal = ExecuteJointTrajectory.Goal()
        goal.trajectory = hold
        goal.control_mode = IMPEDANCE
        goal.gains = self._last_gains
        goal.preemption = LATEST_WINS
        goal.sender_id = "box_opening"
        self._mark_sent()
        send = spin_until_done(self.node, self._execute.send_goal_async(goal), 2.0)
        if send is None or not send.accepted:
            return None, ": the driver did not take the hold"
        return send, None

    def _stop_by_hold(self, stop_when, send, result_future, info):
        """The stroke `send` stopped by a hold where its `stop_when` asks to be held (its stop_hold), sent
        LATEST_WINS in place of it (STOP_BY_HOLD's note), the stroke's own end then waited for (10 s).
        info["stop"] says how and when (s after the goal went out). Returns True: held, the stroke ended
        (PREEMPTED, or SUCCESSFUL as the hold went in); "ended": it ended otherwise (its result says how);
        False: held, and neither its end nor a cancel after it confirmed; None: no hold went out (none asked,
        STOP_BY_HOLD off, no fresh joints, the driver's gates or answer), the caller cancels as before."""
        t0 = float(info["sent_at"])
        stop = info["stop"] = {"asked_s": round(time.monotonic() - t0, 4)}
        try:
            q = getattr(stop_when, "stop_hold", None)
        except Exception as e:  # noqa: BLE001 -- a watch that cannot say where: cancelled as before
            q, stop["why"] = None, "its watch gave no hold (%s)" % e
        if not STOP_BY_HOLD or q is None:
            stop.setdefault("why", "no hold asked" if STOP_BY_HOLD else "STOP_BY_HOLD off")
            return None
        live = self._fresh_joints(max_age=self.GUARD_STALE_S)
        try:
            hsend, why = (None, ": no fresh /joint_states") if live is None else self._send_hold(q, live)
        except Exception as e:  # noqa: BLE001 -- said; cancelled as before
            hsend, why = None, " (%s)" % e
        if hsend is None:
            stop["why"] = "the hold was not taken%s" % why
            log.info("[client] the stroke's stop: the hold was not taken%s — cancelled as before" % why)
            return None
        stop.update(by="hold", taken_s=round(time.monotonic() - t0, 4))
        self._hold_goal, self._released = hsend, False
        self._held_at_stop = ([float(v) for v in q], getattr(self, "_n_sent", 0))
        wrapped = spin_until_done(self.node, result_future, 10.0)
        if wrapped is None:
            # the stroke never said it ended: cancelled too, as a stop always was
            stop["cancelled_too"] = True
            ok = self._stop_confirmed(send, result_future)
            stop["ended_s"] = round(time.monotonic() - t0, 4)
            return True if ok else False
        stop["ended_s"] = round(time.monotonic() - t0, 4)
        code = getattr(getattr(wrapped, "result", None), "error_code", None)
        stop["result"] = driver.RESULT_NAMES.get(code, code)
        return True if code in (driver.PREEMPTED, driver.SUCCESSFUL) else "ended"

    def _touch_for(self, stop_when):
        """What execute asks of the driver's contact monitor for one goal watched by `stop_when`: None where
        nothing (no driver_thresholds on it, a client not compliant or not armed, a monitor that does not
        enforce: exactly as before); else the touch's state — its thresholds, the profile to put back after
        (this run's for the execution, or DEFAULT), and why not, where its service does not answer (then
        nothing is asked: as before)."""
        th = getattr(stop_when, "driver_thresholds", None) if stop_when is not None else None
        if th is None or not self._armed or not bool(getattr(self, "compliant", False)) or not self.driver_enforces():
            return None
        prev = getattr(self, "_contact_profile", None)
        touch = {
            "thresholds_nm": [float(v) for v in th],
            "restore": prev if prev in driver.CONTACT_PROFILES else "default",
        }
        touch.update(fut=None, asked_s=None, in_force_s=None, why=None)
        try:
            from rammp_arm_interfaces.srv import SetContactThresholds
        except ImportError:
            touch["why"] = "these interfaces have no SetContactThresholds (rammp_arm_interfaces < 2.0)"
            return touch
        if getattr(self, "_set_thresholds", None) is None:
            self._set_thresholds = self.node.create_client(SetContactThresholds, CONTACT_THRESHOLDS_SERVICE)
        if not self._set_thresholds.wait_for_service(timeout_sec=0.2):  # now, not in flight
            touch["why"] = "%s does not answer" % CONTACT_THRESHOLDS_SERVICE
        return touch

    def _touch_poll(self, touch, stop_when, info):
        """In flight: the touch's thresholds asked once its watch says its slow part has begun (its
        driver_thresholds_now), never waited on; their answer read when it comes (in_force_s, or why not)."""
        if touch.get("why") is not None:
            return
        t0 = float(info.get("sent_at") or time.monotonic())
        if touch["fut"] is None:
            if getattr(stop_when, "driver_thresholds_now", False):
                fut, why = self._touch_thresholds_ask(touch["thresholds_nm"], timeout_s=0.0)
                touch.update(fut=fut, why=why, asked_s=round(time.monotonic() - t0, 4))
            return
        if touch["in_force_s"] is None and touch["fut"].done():
            got = touch["fut"].result()
            if got is not None and got.accepted:
                touch["in_force_s"] = round(time.monotonic() - t0, 4)
            else:
                touch["why"] = "the driver refused them: %s" % ("no answer" if got is None else got.message)
                log.info("[client] the touch's contact thresholds: %s — the stroke is watched as before" % touch["why"])

    def _touch_restore(self, touch):
        """The run's contact profile for the execution put back after the touch's own thresholds were asked
        (touch["restore"]): said where the driver does not take it (the runner's next execution sets its
        own again, and the run's end DEFAULT)."""
        try:
            got = self.set_contact_profile(touch["restore"])
        except Exception as e:  # noqa: BLE001 -- said; never what stops the run
            got = (False, str(e))
        touch["restored"] = touch["restore"] if got is None or got[0] else None
        if got is not None and not got[0]:
            log.info("[client] the driver's contact profile %s was not put back (%s)" % (touch["restore"], got[1]))

    def _taken_as_touch(self, stop_when, info, touch):
        """A CONTACT_STOP under the touch's own thresholds (execute): the touch, not a halt. The driver's
        latch cleared (clear_contact_latch), the watch told where it stopped (its driver_stopped: judged as a
        stop at its force ceiling), and held there at once where it asks (its stop_hold, as STOP_BY_HOLD's).
        Returns "stopped"; "halted" where the latch was not cleared (latched, as any contact stop was)."""
        t0 = float(info["sent_at"])
        c = (getattr(self, "_driver_health", None) or {}).get("contact") or {}
        joint = "joint %s" % c["last_trip_joint"] if c.get("last_trip_joint") else ""
        ok, said = self.clear_contact_latch()
        stop = info["stop"] = {"by": "driver", "ended_s": round(time.monotonic() - t0, 4), "cleared": ok}
        if not ok:
            info["message"] += (
                " — the driver's contact monitor stopped the stroke at the touch and its latch was not cleared (%s): "
                "clear the arm, then /clear_faults" % said
            )
            self.halted = info["message"]
            return "halted"
        taker = getattr(stop_when, "driver_stopped", None)
        stop["taken"] = bool(taker(info["progress"], why=joint)) if taker is not None else False
        q = getattr(stop_when, "stop_hold", None) if STOP_BY_HOLD else None
        live = self._fresh_joints(max_age=self.GUARD_STALE_S) if q is not None else None
        if q is not None and live is not None:
            try:
                hsend, why = self._send_hold(q, live)
            except Exception as e:  # noqa: BLE001 -- the hold after it (depth_press.compliant_hold) tries again
                hsend, why = None, " (%s)" % e
            if hsend is not None:
                self._hold_goal, self._released = hsend, False
                self._held_at_stop = ([float(v) for v in q], getattr(self, "_n_sent", 0))
                stop["taken_s"] = round(time.monotonic() - t0, 4)
            else:
                stop["why"] = "the hold was not taken%s" % why  # compliant_hold sends it again
        info["message"] = "the driver's contact monitor stopped it at the touch%s" % (" (%s)" % joint if joint else "")
        log.info("[client] %s; its latch cleared" % info["message"])
        return "stopped"

    # The driver sends a feedback every sampler tick, 1 kHz by code, its
    # `actual` the measured joints (kinova-gen3-driver 94736cd
    # supervisor.cpp), and what this node hears of it is deserialized here
    # anyway: every FEEDBACK_EVERY-th heard is kept (~100 a second, if all
    # are; how many are has never been measured — the side file's times
    # say) with its fraction (the driver's own trajectory clock) and when it
    # was heard — the newest FEEDBACK_KEEP, a minute of motion (the longest
    # of 2026-10-28 flew 9.2 s, 15:46:37's way in) — for the run record's
    # side file (runner._keep_flight)
    FEEDBACK_EVERY = 10
    FEEDBACK_KEEP = 6000

    def execute(self, traj, speed, guard=None, while_running=None, stop_when=None, gains=None):
        """Run one trajectory on the driver; outcome 'arrived' | 'touch' | 'failed' | 'halted'.

        'halted': the driver ended it HALTED (the e-stop) or NOT_AUTHORIZED
        (control lost). It latches self.halted: from then on this raises
        abort.ArmHalted before anything is sent, as gripper_send does, and
        prime_compliant and release send nothing (REVIEW_RULES C5).

        A COMPLIANT client (self.compliant, press_demo's default since
        2026-10-27) flies it in the driver's joint impedance, under `gains`
        (an ImpedanceGains profile; None: this client's compliant_gains,
        STIFF), and nothing it reads stops it: a guard only watches — its
        would-be trip is in info["would_trip"], a silent stream is skipped —
        and the leg runs to its end. The arm yields instead; the e-stop and
        Ctrl+C remain, and a Ctrl+C's cancel is followed by a release: the
        spring then holds where the arm stands, not toward the cancelled
        goal's reference (release). info["gains"] is the profile sent, None
        in position.

        `speed` dilates the trajectory's time base (the driver has no speed
        scale of its own); 1.0 flies it as planned or re-timed. Nothing is
        sent unless the client is armed and the trajectory passes the gates
        the driver lacks (runtime/driver.py): fresh live joints at its start,
        velocities under the limits, time running forward.

        With a guard: feedback progress arms it, /joint_states efforts feed
        it; a trip cancels the goal — the driver stops and holds its last
        reference, so the contact load stays on.

        `stop_when(progress)`: polled while the motion flies with the
        driver's progress fraction; the first True cancels the goal and
        returns 'stopped'. This is how a search ends the moment it finds
        what it was looking for, leaving the arm where it saw it — and how
        a reach that carries its own descent stops at the junction when the
        box has not been confirmed by then.

        `while_running` (UNGUARDED legs only): a callable run once right
        after the goal is accepted — the next phase's planning, hidden under
        this motion instead of after it (the planner is its own container).
        Its blocking plans spin this same node, so feedback keeps flowing;
        its result lands in info["while_running"], an exception in
        info["while_running_error"], its own time in info["while_running_s"]
        — never past the cancel path.

        Once the goal goes out, info["sent_at"] is when (time.monotonic()),
        info["sent_traj"] the trajectory sent (dilated where `speed` asked)
        and info["feedback_q"] what flew: every FEEDBACK_EVERY-th feedback
        as (when it was heard, its fraction, the measured joints, the
        gripper's knuckle then — None before one was heard). The same
        info is self.last_execution from the call's start: a Ctrl+C raises
        through here, once the cancel and the release are out, with
        nothing returned.

        The touch (a stop_when that is press_contact.PressContact's, the press's): where it asks to be held
        where it stops (its stop_hold), the stop is that hold, sent LATEST_WINS in place of the goal
        (STOP_BY_HOLD), the cancel only where the driver does not take it; info["stop"] says which and when.
        Where it asks for every sample (its every_sample), info["feedback_now"] is the newest heard. And where
        it carries the driver's contact thresholds (its driver_thresholds) and the driver ENFORCES its contact
        monitor (its diagnostics say so): they are asked once its slow part begins (its
        driver_thresholds_now), the run's profile put back after the execution, and a CONTACT_STOP while they
        stand is the touch (_taken_as_touch: the latch cleared, the watch told, "stopped"), not a halt; one
        whose latch is not cleared halts as before. Observing, the driver is asked nothing: as before."""
        touch = self._touch_for(stop_when)
        self._touch = touch
        try:
            outcome, info = self._execute_one(traj, speed, guard, while_running, stop_when, gains)
            if outcome == "contact_stop":
                outcome = self._taken_as_touch(stop_when, info, touch)
        finally:
            self._touch = None
            if touch is not None and touch.get("fut") is not None:
                self._touch_restore(touch)
        if touch is not None:  # what was asked of the driver's monitor, and what came of it
            info["driver_touch"] = {k: v for k, v in touch.items() if k != "fut" and v is not None}
        return outcome, info

    def _execute_one(self, traj, speed, guard, while_running, stop_when, gains):
        """execute()'s one goal: the outcome, or 'contact_stop' where the driver's contact monitor stopped it
        under the touch's own thresholds (self._touch in force), for execute to take as the touch."""
        info = {"message": "", "progress": 0.0, "torque_peak": None, "gains": None}
        self.last_execution = info
        if self._abort is not None and self._abort.requested:
            raise KeyboardInterrupt  # aborted before this leg ever started
        if getattr(self, "halted", None):
            raise ArmHalted(self.halted)  # the driver halted a goal before: nothing more is sent
        if not self._armed:
            info["message"] = "motion disabled: the client was not armed (--execute)"
            return "failed", info
        if not self._execute.wait_for_server(timeout_sec=5.0):
            info["message"] = "execute_joint_trajectory not available — is the arm node up?"
            return "failed", info
        flown = traj if float(speed) == 1.0 else driver.dilate(traj, speed)
        # a guarded leg starts on a sample fresher than its own limit, not
        # one merely flowing (EFFORT_STALE_S): flatbot 2026-10-27 15:34, the
        # re-aim after the aim's computing started on a 0.3 s old one and its
        # guard called the stream lost 10 ms in, the arm never having moved
        compliant = bool(getattr(self, "compliant", False))
        live = self._fresh_joints(max_age=None if guard is None or compliant else 0.5 * self.GUARD_STALE_S)
        if live is None:
            info["message"] = "no fresh /joint_states — refusing to send a trajectory"
            return "failed", info
        why = driver.refusal(flown, live, JOINT_VMAX)
        if why:
            info["message"] = "refused before sending: " + why
            return "failed", info
        goal = ExecuteJointTrajectory.Goal()
        goal.trajectory = flown
        goal.control_mode = IMPEDANCE if compliant else POSITION
        if compliant:
            # every compliant goal names its profile: a bare one flies the
            # driver's session default, MEDIUM (Kq 80/30), as all six goals of
            # 2026-10-27 16:23 did. A POSITION goal names none: the driver
            # refuses gains it cannot apply
            spec = gains if gains is not None else getattr(self, "compliant_gains", COMPLIANT_RUN_GAINS)
            fill_gains(goal.gains, spec)
            info["gains"] = spec if isinstance(spec, CustomGains) else int(spec)
        goal.preemption = QUEUE  # never displace a goal that is still settling
        goal.sender_id = "box_opening"
        self._note_sent(goal)
        # what flew, at the price of a count and an append a feedback
        kept, every, heard = deque(maxlen=self.FEEDBACK_KEEP), self.FEEDBACK_EVERY, 0
        # every sample, the newest only, for a stop_when that reads each (the touch's force ceiling)
        now_too = bool(getattr(stop_when, "every_sample", False))

        def _fb(msg):
            nonlocal heard
            info["progress"] = float(msg.feedback.fraction_complete)
            if now_too:
                info["feedback_now"] = (time.monotonic(), info["progress"], list(msg.feedback.actual.positions))
            if heard % every == 0:
                # the knuckle beside the arm's joints: when a lid slips out of the fingers
                # (10-30 13:28) is otherwise read only at the close and at the table
                kept.append(
                    (time.monotonic(), info["progress"], list(msg.feedback.actual.positions), self._gripper_pos)
                )
            heard += 1
            if guard is not None:
                guard.on_progress(info["progress"])

        # goal_in_flight makes SIGINT set the flag instead of raising: the
        # loop below then delivers the cancel on a LIVE context (abort.py)
        if self._abort is not None:
            self._abort.goal_in_flight = True
        unwinding = False
        try:
            info.update(sent_at=time.monotonic(), sent_traj=flown, feedback_q=kept)
            send = spin_until_done(
                self.node,
                self._execute.send_goal_async(goal, feedback_callback=_fb),
                10.0,
            )
            if send is None or not send.accepted:
                down = driver.health_refusal(getattr(self, "_driver_health", None))
                if down:
                    # the driver's link to the arm is down, or it is e-stopped: the arm is not the
                    # run's to move, as after a HALTED goal (REVIEW_RULES C5). Latched
                    info["message"] = "goal rejected by the driver: " + down
                    self.halted = info["message"]
                    return "halted", info
                if compliant:
                    why = "a mode change while moving, or its %s gains refused" % IMPEDANCE_NAMES.get(
                        info["gains"], "profile %s" % (info["gains"],)
                    )
                else:
                    why = "or a mode change while moving"
                info["message"] = (
                    "goal rejected by the driver (its link to the arm down, a contact stop latched, a stream "
                    "session open, %s)" % why
                )
                return "failed", info
            result_future = send.get_result_async()
            contact = False
            stopped = False
            aborted = False
            t0 = time.monotonic()
            try:
                if while_running is not None and guard is None:
                    # INSIDE the cancel backstop: a second Ctrl+C raised from
                    # the hosted plan must still reach the cancel below, and
                    # a first Ctrl+C that only set the flag while the motion
                    # finished under the plan must not be swallowed (review
                    # 2026-09-02)
                    t_ahead = time.monotonic()
                    try:
                        info["while_running"] = while_running()
                    except KeyboardInterrupt:
                        raise
                    except Exception as exc:  # a failed lookahead is not a failed leg
                        info["while_running_error"] = str(exc)
                    finally:
                        info["while_running_s"] = time.monotonic() - t_ahead
                    if self._abort is not None and self._abort.requested:
                        self._cancel_confirm(send, result_future)
                        aborted = True
                while not aborted and not result_future.done():
                    if self._abort is not None and self._abort.requested:
                        self._cancel_confirm(send, result_future)
                        aborted = True
                        break
                    rclpy.spin_once(self.node, timeout_sec=0.05)
                    if guard is not None:
                        eff = self.wrist_efforts(max_age=self.GUARD_STALE_S)
                        t_drain = time.monotonic()
                        while eff is None and time.monotonic() - t_drain < self.GUARD_DRAIN_S:
                            rclpy.spin_once(self.node, timeout_sec=0.0)
                            eff = self.wrist_efforts(max_age=self.GUARD_STALE_S)
                        if eff is None and compliant:
                            pass  # it only watches: a silent stream stops nothing
                        elif eff is None:
                            # a guard that has lost its senses is no guard:
                            # stop the stroke instead of pressing blind
                            ok = self._stop_confirmed(send, result_future)
                            info["message"] = (
                                "effort stream lost during guarded leg — "
                                "cancelled (guard blind > %.1f s)%s"
                                % (self.GUARD_STALE_S, "" if ok else " (stop unconfirmed)")
                            )
                            return "failed", info
                        if eff is None:
                            tripped = False
                        elif getattr(guard, "wants_joints", False):
                            # the same /joint_states message as the efforts:
                            # the guard takes gravity out at these joints
                            tripped = guard.on_efforts(eff, list(self._q))
                        else:
                            tripped = guard.on_efforts(eff)
                        if tripped and compliant:
                            # watched, not obeyed: the leg flies on
                            info.setdefault("would_trip", round(float(guard.peak or 0.0), 2))
                        elif tripped:
                            if not self._stop_confirmed(send, result_future):
                                # never a contact height off an arm that may
                                # have flown on, nor a push on top of it
                                info["torque_peak"] = guard.peak
                                info["message"] = "guard tripped; the driver did not confirm the stop — check the arm"
                                return "failed", info
                            contact = True
                            break
                    # after the guard: the age it judges is the stream's, not
                    # a stop_when's own time (an in-flight confirm runs the
                    # wrist's depth fix here)
                    if stop_when is not None and stop_when(info["progress"]):
                        held = self._stop_by_hold(stop_when, send, result_future, info) if compliant else None
                        if held == "ended":
                            break  # the goal ended otherwise as the hold went in: its result says how
                        if held is False or (held is None and not self._stop_confirmed(send, result_future)):
                            info["message"] = "stop_when: the driver did not confirm the stop — check the arm"
                            return "failed", info
                        if held is None and "stop" in info:
                            info["stop"].update(by="cancel", ended_s=round(time.monotonic() - info["sent_at"], 4))
                        stopped = True
                        break
                    if getattr(self, "_touch", None) is not None:
                        self._touch_poll(self._touch, stop_when, info)
                    if time.monotonic() - t0 > 240:
                        spin_until_done(self.node, send.cancel_goal_async(), 3.0)
                        info["message"] = "execution watchdog timeout (240 s)"
                        return "failed", info
            except KeyboardInterrupt:
                # backstop: default-handler CLIs and the second-Ctrl+C
                # escalation land here; try the cancel, promise nothing
                spin_until_done(self.node, send.cancel_goal_async(), 3.0)
                log.info("\nCtrl+C — cancel sent (unconfirmed; check the arm)")
                if compliant:
                    self.release()  # LATEST_WINS: it displaces the goal too, if the cancel did not land
                raise
            if aborted:
                if compliant:
                    # the cancel left the spring pulling toward the goal's
                    # last reference, its feed-forward still on: let it go
                    self.release()
                raise KeyboardInterrupt  # unwind AFTER the confirmed cancel
        except BaseException:
            unwinding = True
            raise
        finally:
            if self._abort is not None:
                self._abort.goal_in_flight = False
                if self._abort.requested and not unwinding:
                    # a Ctrl+C that landed in the spin delivering the result
                    # (or a rejection) only set the flag: the goal is over,
                    # so nothing to cancel — but it must not be swallowed
                    raise KeyboardInterrupt
        if guard is not None:
            info["torque_peak"] = guard.peak
        if contact:
            info["message"] = "torque guard trip"
            return "touch", info
        if stopped:
            info["message"] = "stopped part-way: what it was watching for happened"
            return "stopped", info
        wrapped = result_future.result()
        if wrapped is None:
            info["message"] = "no result"
            return "failed", info
        result = wrapped.result
        if result.error_code == driver.SUCCESSFUL:
            info["message"] = "arrived"
            if "would_trip" in info:
                info["message"] = "arrived (compliant: the guard would have stopped it at %.1f Nm)" % info["would_trip"]
            return "arrived", info
        info["message"] = driver.result_message(result.error_code, result.error_string)
        touch = getattr(self, "_touch", None)
        if result.error_code == driver.CONTACT_STOP and touch is not None:
            self._touch_poll(touch, stop_when, info)  # its answer may have come with the stop
            if touch.get("in_force_s") is not None:
                return "contact_stop", info  # under the touch's own thresholds: execute takes it as the touch
        if result.error_code in driver.LOST_CONTROL:
            # the e-stop, control lost, or the driver's contact stop: the arm is not the run's to
            # move (REVIEW_RULES C5). Latched: every goal after this one is refused before it is sent
            if result.error_code == driver.CONTACT_STOP:
                c = (getattr(self, "_driver_health", None) or {}).get("contact") or {}
                info["message"] += (
                    " — the driver's contact monitor stopped the arm%s; clear the arm, then /clear_faults"
                    % (" (joint %s)" % c["last_trip_joint"] if c.get("last_trip_joint") else "")
                )
            self.halted = info["message"]
            return "halted", info
        return "failed", info

    # -- services / gripper ------------------------------------------------
    def set_world(self, world, exit_s=None):
        """Box opening sends the planner no world (worlds.py): it plans in
        the one its deployment started it with, world_empty.yaml on flatbot.
        Kept as the one place every plan and replan asks, so nothing is
        handed to the planner anywhere else; `world` (worlds.PLANNER_WORLD)
        is what it records as held.

        The one thing it does hand the planner (owner 2026-11-12, worlds.py),
        where the deployment switches it on (worlds.table_box_on): the run's
        measured table while a way HOME is planned. `world` is then a table
        world's name, and its box (worlds.table_box) is sent through the
        planner's update_scene, replacing the boxes added to its world; any
        other name clears them, by an empty update_scene (answered, so the
        next plan is made without it). The first call clears whatever the
        planner holds: a run that died while it held a table leaves none
        behind. A table box the planner refuses (another planning frame,
        say) is said once and HOME is planned as without one. So is one that
        gets no answer, which may still land: it counts as held, and is
        cleared when the plans are made (planner_own_world). `exit_s` is
        _send_boxes's."""
        from box_opening import worlds

        want = str(world)
        if not worlds.table_box_on():
            self.world_held = want
            return True, "box opening sends the planner nothing: it plans in the world it was started with"
        if want == self.world_held:
            return True, "held"
        box = worlds.table_box(want)
        if box is not None:
            # held from before it is sent: should the wait for its answer raise, the box is still cleared
            was, self.world_held = self.world_held, want
            ok, msg = self._send_boxes([box], exit_s)
            if not ok and not getattr(self, "_table_box_refused", False):
                self._table_box_refused = True
                log.info("[client] the planner did not take the table box (%s): HOME is planned without it" % msg)
            if ok is not False:
                return True, msg
            self.world_held = was
            want = worlds.PLANNER_WORLD  # refused: the planner keeps the boxes it had
            if want == self.world_held:
                return True, "the planner keeps its own world: %s" % msg
        ok, msg = self._send_boxes([], exit_s)
        if ok:
            self.world_held = want
            return True, msg
        # the planner may still hold the table: said, and asked again before the next plan
        log.info("[client] the table box was not cleared (%s): the planner's plans may still know the table" % msg)
        return True, msg

    def _send_boxes(self, boxes, exit_s=None):
        """(ok, message) of the planner's update_scene with `boxes` (world obstacles' dicts, upright, in the
        planning frame) as ALL the boxes added to its world: an empty list clears them. Its own world stays,
        and it pads each box as it pads that. ok False: refused, or never sent (no service), and the planner
        keeps the boxes it had; None: no answer, and the request may still land. A service call and nothing
        else: no goal goes to the arm.

        During a run the service is waited for 2 s and its answer 10 s, and neither once a Ctrl+C is asked for
        (the abort flag): a lookahead's scene call is made while a motion flies, and that motion's cancel is
        sent only when the lookahead returns (execute). The request still goes out where the service is there,
        and the answer is then None. `exit_s` (the exit clear's, which runs after any Ctrl+C): both waits are
        that long, whatever the flag."""
        wait_s, answer_s, abort = (2.0, 10.0, self._abort) if exit_s is None else (exit_s, exit_s, None)
        if UpdateScene is None:
            return False, "no update_scene service"
        while not self._update_scene.wait_for_service(timeout_sec=0.0 if _asked(abort) else min(0.25, wait_s)):
            wait_s -= 0.25
            if wait_s <= 0.0 or _asked(abort):
                return False, "no update_scene service"
        req = UpdateScene.Request(frame_id=self._base_frame, replace=True)
        for b in boxes:
            box = CollisionBox(name=str(b["name"]))
            p, d = box.pose.position, box.dims
            p.x, p.y, p.z = (float(v) for v in b["position"])
            d.x, d.y, d.z = (float(v) for v in b["dims"])
            box.pose.orientation.w = 1.0
            req.boxes.append(box)
        res = spin_until_done(self.node, self._update_scene.call_async(req), answer_s, abort=abort)
        if res is None:
            if _asked(abort):
                return None, "update_scene's answer was not waited for (a Ctrl+C)"
            return None, "update_scene did not answer in %.0f s" % answer_s
        return bool(res.success), str(res.message or "")

    def planner_own_world(self, exit_s=None):
        """Clear the table box if this client may have left it in the planner (after a way HOME is planned or
        re-planned, and as a run ends: cli_common.init_runtime, with an `exit_s` that fits the node's kill).
        Nothing is sent where the planner holds none of box opening's."""
        from box_opening import worlds

        if worlds.table_box_on() and worlds.table_box(self.world_held) is not None:
            self.set_world(worlds.PLANNER_WORLD, exit_s)

    def gripper_cmd(self, position):
        """Command the gripper and wait (knuckle rad: 0.0 open .. 0.8 closed);
        position None = query only (the live knuckle, no motion).
        Returns (ok, position, stalled)."""
        if position is None:
            return self._gripper_pos is not None, self._gripper_pos or 0.0, False
        handle = self.gripper_send(position)
        if handle is None:
            return False, 0.0, False
        return self.gripper_join(handle)

    def gripper_send(self, position):
        """Start a gripper command (knuckle rad) and return a handle WITHOUT
        waiting, or None when it cannot be sent.

        Lets a close overlap the motion that follows it — the fingers shut
        while the arm transits instead of the arm standing still for the
        whole close; the driver's gripper is not a control mode, so it rides
        alongside a trajectory by design. The caller MUST join before
        anything that depends on the fingers having arrived."""
        if self._abort is not None and self._abort.requested:
            raise KeyboardInterrupt  # the operator stopped the run: no more motion
        if getattr(self, "halted", None):
            raise ArmHalted(self.halted)  # the driver halted a goal: nothing more is sent
        if not self._armed:
            return None
        if self._gripper_pos is None:
            t0 = time.monotonic()
            while self._gripper_pos is None and time.monotonic() - t0 < 2.0:
                rclpy.spin_once(self.node, timeout_sec=0.1)
            if self._gripper_pos is None:
                return None  # no knuckle reading: nothing could confirm the command
        self._gripper_target = driver.setpoint_position(position)
        self._publish_gripper()
        return GripperHandle(float(position), float(self._gripper_pos), time.monotonic())

    def _publish_gripper(self):
        """Send the pending setpoint; also the re-send timer's callback."""
        if self._gripper_target is None:
            return
        msg = GripperSetpoint()
        msg.position = float(self._gripper_target)
        # sent on every message: the driver keeps neither speed nor force
        msg.speed = GRIPPER_SPEED
        msg.force = GRIPPER_FORCE
        self._gripper_pub.publish(msg)

    def gripper_join(self, handle):
        """Wait out a gripper_send: (ok, position, stalled), the same verdict
        as gripper_cmd — the overlap must not change what callers verify.

        The driver's gripper reports no result, so completion is read off the
        knuckle in /joint_states (driver.GripperWait): at the target; moved
        and then still (closed on the knob, a stall the grip band judges);
        or never moved at all (a failure). Re-sending stops once it is in.

        The wait is timed from HERE, not from the dispatch: a deferred command
        is meant to sit pending through the motion it overlaps, and that motion
        can outlast the timeout on its own — in slow mode the scan flight did,
        and the join reported a closed gripper as a failure without ever
        reading it (field 2026-09-14). GripperWait still counts "never moved"
        from the dispatch, where that question belongs."""
        wait = driver.GripperWait(handle.target, handle.start, handle.t0)
        deadline = time.monotonic() + self.GRIPPER_TIMEOUT_S
        last_at = None  # when the reading judged last arrived
        try:
            while time.monotonic() < deadline:
                rclpy.spin_once(self.node, timeout_sec=0.02)
                pos, at = self._gripper_pos, self._eff_at
                if pos is None or at == last_at:
                    # nothing new: an old reading is judged once only, as wait_still does.
                    # Judged again it would read as stillness through a stream pause, and
                    # a close still moving would be taken for one that stopped
                    continue
                # fresh: close enough to the reading before it (the first one, to now)
                gap = (at - last_at) if last_at is not None else (time.monotonic() - at)
                last_at = at
                done = wait.update(pos, at, gap <= self.GRIPPER_STREAM_GAP_S)
                if done is not None:
                    return done
            return False, float(self._gripper_pos or 0.0), False
        finally:
            self._gripper_target = None
