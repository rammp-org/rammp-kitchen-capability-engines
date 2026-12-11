"""One smooth joint motion streamed on the driver's joint_velocity controller, the tool's force watched.

A trajectory goal can't be ended by a touch this soft: the driver's own contact detection only observes (gen_1_5). Each
tick reads /ee_state and the joints, and sends the reference's joint velocity plus a P term on the joint error.

Every stop closes the session (leaving `arm.stream`'s block): the driver holds at the measured joints.
"""

import time

import numpy as np
import rammp_arm
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

JOINT_CONTROLLER = "joint_velocity"
JOINT_GAIN = 3.0  # 1/s, on the measured joint error
RATE_HZ = 100.0  # setpoint rate (10x self.arm's stream timeout, 0.1 s)
LEAD_S = 0.04  # s, the velocity sent is the reference's this far ahead: the arm follows about this late
END_DEG = 0.3  # done when its time is up and every joint is this close ...
SETTLE_S = 1.5  # ... within this long of its time
# Stops
STOP_FORCE_N = 12.0  # the tool's force this far off its value at the start
STOP_JOINT_DEG = 4.0  # a joint this far from its reference ...
STOP_TRACK_M = 0.03  # ... or the tool
TOUCH_TICKS = 5  # the upward force over `touch_up` this many ticks running is a touch


class Abort(Exception):
    """A streamed move stopped: the session is closed and the driver holds."""


class Touched(Abort):
    """The upward force rose over `touch_up`."""


def tool_state(arm):
    """(tool position, force) from /ee_state: the flange, the tool TOOL_Z along its z."""
    ee = arm.ee_state()
    R = Rotation.from_quat(ee.orientation)
    return np.asarray(ee.position) + R.apply([0.0, 0.0, rammp_arm.TOOL_Z]), np.asarray(ee.force)


def stream_joints(arm, fk, ref, label, log, *, touch_up=None):
    """One smooth motion along `ref` (t, q, qd: timed joints from where the arm is) on the joint_velocity controller.
    Raises Touched once the tool's vertical force (N, + up) is over `touch_up`; Abort when the force moves more than
    STOP_FORCE_N off its start, or the tool or a joint strays. `fk`: joints -> 4x4 tool pose.

    A Stop or a cancel ends it within a tick: send() raises Cancelled. It is never paused (the session would time out
    at the driver), so the step that runs it reports pausable=False."""
    t_ref, q_ref, qd_ref = (np.asarray(a, dtype=float) for a in ref)
    path = CubicHermiteSpline(t_ref, q_ref, qd_ref)
    speed, T = path.derivative(), float(t_ref[-1])
    arm.get_state()  # reads rammp_arm.TOOL_Z from the driver's model (once per process)
    p0, f0 = tool_state(arm)
    r0 = fk(q_ref[0])[:3, 3]
    worst_m = worst_deg = peak = t = 0.0
    touching = 0
    try:
        with arm.stream(JOINT_CONTROLLER) as s:
            t0 = time.monotonic()
            while True:
                t = time.monotonic() - t0
                q = np.asarray(arm.raw_joints(), dtype=float)
                p, f = tool_state(arm)
                expected = path(min(t, T))
                error = (expected - q + np.pi) % (2 * np.pi) - np.pi
                off_deg = float(np.degrees(np.abs(error).max()))
                off_m = float(np.linalg.norm((p - p0) - (fk(expected)[:3, 3] - r0)))
                force = float(np.linalg.norm(f - f0))
                worst_m, worst_deg, peak = max(worst_m, off_m), max(worst_deg, off_deg), max(peak, force)
                where = f"at {min(t / T, 1.0):.0%}"
                if not np.isfinite([force, off_m, off_deg]).all():  # never over a limit: it would watch nothing
                    raise Abort(f"{label}: the arm's state is not a number (a fault?) {where} -- stopped, HOLDING HERE")
                touching = touching + 1 if touch_up is not None and f[2] > touch_up else 0
                if touching >= TOUCH_TICKS:
                    raise Touched(f"{label}: {f[2]:.1f} N up {where}")
                if force > STOP_FORCE_N:
                    raise Abort(f"{label}: force {force:.1f} N off its start {where} -- stopped, HOLDING HERE")
                if off_m > STOP_TRACK_M or off_deg > STOP_JOINT_DEG:
                    raise Abort(
                        f"{label}: {off_m * 1000:.0f} mm / {off_deg:.1f} deg off {where} -- stopped, HOLDING HERE"
                    )
                if t >= T:
                    if off_deg < END_DEG:
                        return
                    if t > T + SETTLE_S:
                        raise Abort(f"{label}: {off_deg:.1f} deg short after {t:.1f} s -- stopped, HOLDING HERE")
                s.send((speed(min(t + LEAD_S, T)) if t < T else 0.0) + JOINT_GAIN * error)
                time.sleep(1.0 / RATE_HZ)
    finally:
        log(
            f"{label}: {t:.1f} s of {T:.1f}; at most {worst_m * 1000:.1f} mm / {worst_deg:.1f} deg off, "
            f"force {peak:.1f} N"
        )
