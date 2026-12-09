"""The chair's speed near a fence (the cabinet's or the door's, kept approach_chair_margin_m off, or
the reach window's edge b_max): a braking-distance ramp, so a chair driving at most allowed_speed()
stops before the fence even if this node's next twist never comes and its odometry is stale. Pure.

What the chair does with a twist (RAMMP-mib-fw origin/main 53fe07b, MIBconfig.hpp and
mib_system.cpp; the LOW profile, which shelf view asks for: base_profile 0):

    the MIB        reads the twist on its 20 ms state task (state_task_interval), runs it through
                   espp's TrajectoryPlanner (50 Hz) and sends the wheels a speed every 50 ms
                   (motor_command_task_interval): up to MIB_PIPELINE_S after the twist
    the wheels     ~0.3 s behind the planner (MIBconfig.hpp, NORMAL profile's notes: "plus ~0.3 s of
                   wheel lag"); fridge's base_close.py (12-02/03 chair runs) models it as a 0.25 s
                   first-order lag (TAU_PLANT). WHEEL_LAG_S takes the larger, as a dead time
    braking        LOW: 0.35 m/s, 0.5 m/s^2 up and down (no separate stopping value, no jerk),
                   trapezoidal. A zero twist is a target of (0, 0), ramped at that 0.5. Not measured
                   on the chair: DECEL_MPS2 uses 80% of it
    a lost twist   300 ms after the last one (twist_setpoint_timeout), checked every 20 ms, the MIB
                   stop()s: the same ramp. So a node that dies stops the chair TWIST_TIMEOUT_S late
    odometry       /base/odom at ~50 Hz, stamped at the wheels' measurement; a hall step is 4.6 mm
                   and the wheel-angle filter can trail a few steps while accelerating

The worst case is the node's last twist. Odometry `odom_age` old put the chair `remaining` short of
the fence. From there the wheels still run on the twists already sent, at most `in_flight` (the
fastest sent over the last IN_FLIGHT_S, or the chair's measured speed if higher), for

    odom_age + MIB_PIPELINE_S + WHEEL_LAG_S

then come down toward this twist's v (at DECEL_MPS2), hold it until the MIB notices the silence
(TWIST_TIMEOUT_S after this twist) and brake to 0. With h = max(in_flight, v):

    stopping_distance = h (odom_age + MIB_PIPELINE_S + WHEEL_LAG_S) + v TWIST_TIMEOUT_S
                        + ((h - v)^2 + v^2) / (2 DECEL_MPS2)

allowed_speed() is the largest v whose stopping distance fits in remaining - margin, and 0 if none
does (the chair is already too fast for the fence: brake). A twist that does come is sent every
TWIST_PERIOD_S (< TWIST_TIMEOUT_S), so the case with the node alive is inside this one; and each
twist allowed is safe as the last, so the chair can't overrun whenever the node dies. Apply it as a
CLAMP on the commanded speed, never through a slower ramp-down: a command ramped down at the
approach's 0.08 m/s^2 takes 0.14 m to stop from 0.15 m/s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TWIST_PERIOD_S = 0.05  # base_follow: a twist every 5th 10 ms tick
TWIST_TIMEOUT_S = (
    0.32  # MIBconfig.hpp twist_setpoint_timeout 300 ms, checked on the 20 ms state task
)
MIB_PIPELINE_S = 0.07  # state task 20 ms + motor command task 50 ms
WHEEL_LAG_S = 0.30  # MIBconfig.hpp "~0.3 s of wheel lag"; base_close TAU_PLANT 0.25
DECEL_MPS2 = 0.4  # LOW profile 0.5 m/s^2 (MIBconfig.hpp drive_profile_low), 80% of it: unmeasured
ODOM_AGE_MAX_S = 0.25  # base_follow.ODOM_STALE_S: older, the loop stops the chair anyway

# Recommended margins (m), kept between the stopping point and the fence, on top of the braking
# distance: odometry (hall steps of 4.6 mm, the filter trailing a few while accelerating) and
# the chair's unmeasured response. The cabinet and door fences are approach.chair_room's, which
# already hold the footprint approach_chair_margin_m (0.08) off the fridge.
MARGIN_COLLISION_M = 0.03  # the cabinet's and the door's fences
MARGIN_REACH_M = 0.02  # the reach window's edge b_max: an overrun costs reach, not contact


@dataclass(frozen=True)
class ChairResponse:
    """How the chair answers a twist; the defaults are gen_1_5's MIB on the LOW profile."""

    decel_mps2: float = DECEL_MPS2
    timeout_s: float = TWIST_TIMEOUT_S
    pipeline_s: float = MIB_PIPELINE_S
    wheel_lag_s: float = WHEEL_LAG_S

    def in_flight_time(self, odom_age_s: float = 0.0) -> float:
        """s the wheels keep running on twists already sent, from the odometry's measurement."""
        return max(0.0, float(odom_age_s)) + self.pipeline_s + self.wheel_lag_s


MIB_LOW = ChairResponse()
# ramp_speed's lead on top of the in-flight window: base_close's 0.25 s first-order wheel lag
# (TAU_PLANT), which stopping_distance folds into WHEEL_LAG_S's dead time. A chair with both (a
# first-order lag behind the dead time) runs on longer than the clamp's model; ramping down this
# much earlier keeps it easing in, and its overrun with stale odometry inside the margins
RAMP_LAG_S = 0.25
# how far back the twists sent count as in flight (allowed_speed's in_flight): the stale limit,
# the MIB's pipeline, the wheels' lag and one twist period
IN_FLIGHT_S = ODOM_AGE_MAX_S + MIB_PIPELINE_S + WHEEL_LAG_S + TWIST_PERIOD_S


def stopping_distance(
    v_mps: float, odom_age_s: float = 0.0, in_flight: float = 0.0, resp: ChairResponse = MIB_LOW
) -> float:
    """m the chair can still travel past where odometry `odom_age_s` old put it if a twist of
    |v_mps| is the last it gets, with twists up to `in_flight` m/s already on their way."""
    v = abs(float(v_mps))
    h = max(v, abs(float(in_flight)))
    a = resp.decel_mps2
    return (
        h * resp.in_flight_time(odom_age_s) + v * resp.timeout_s + ((h - v) ** 2 + v * v) / (2 * a)
    )


def allowed_speed(
    remaining_m: float,
    odom_age_s: float = 0.0,
    in_flight: float = 0.0,
    margin_m: float = 0.0,
    v_max: float = math.inf,
    resp: ChairResponse = MIB_LOW,
) -> float:
    """The fastest speed (m/s, >= 0, at most v_max) the chair may be commanded now toward a fence
    `remaining_m` ahead of it (measured on odometry `odom_age_s` old), so it stops `margin_m` short
    of the fence even if no other twist follows: the largest v with stopping_distance(v,
    odom_age_s, in_flight) <= remaining_m - margin_m. `in_flight`: the fastest twist sent over the
    last IN_FLIGHT_S s (or the chair's measured speed, if higher). 0 when no v fits (brake)."""
    d = float(remaining_m) - float(margin_m)
    h = abs(float(in_flight))
    if not d > 0.0 or not (math.isfinite(odom_age_s) and math.isfinite(h)):
        return 0.0
    a, t_in, tau = resp.decel_mps2, resp.in_flight_time(odom_age_s), resp.timeout_s
    # v >= h: v (t_in + tau) + v^2 / 2a = d
    t = t_in + tau
    v = a * (math.sqrt(t * t + 2.0 * d / a) - t)
    if v < h:
        # v < h: v^2 / a + v (tau - h / a) + h^2 / 2a + h t_in - d = 0, the larger root
        b, c = tau - h / a, h * h / (2.0 * a) + h * t_in - d
        disc = b * b - 4.0 * c / a
        if disc < 0.0:
            return 0.0
        v = (-b + math.sqrt(disc)) * a / 2.0
        if v < 0.0:
            return 0.0
    return max(0.0, min(float(v_max), v))


def in_flight_window(odom_age_s: float = 0.0, resp: ChairResponse = MIB_LOW) -> float:
    """s back over which a twist sent can still move the wheels after odometry `odom_age_s` old was
    measured: the in-flight time and one twist period (the state task's pick-up). allowed_speed's
    in_flight is the fastest twist sent over it (and the chair's measured speed, which covers the
    MIB's planner still braking from older ones); IN_FLIGHT_S is it at the stale limit."""
    return resp.in_flight_time(odom_age_s) + TWIST_PERIOD_S


def ramp_speed(
    remaining_m: float,
    odom_age_s: float = 0.0,
    margin_m: float = 0.0,
    v_max: float = math.inf,
    resp: ChairResponse = MIB_LOW,
) -> float:
    """A command that comes down smoothly toward a fence: allowed_speed with nothing faster in
    flight and the in-flight time longer by in_flight_window and RAMP_LAG_S. Clamped by
    allowed_speed alone, a command stays at full speed until the twists in flight (all at full
    speed) leave no v that fits, then drops to 0 (from 0.15 m/s: over the last 5 cm before the
    8.6 cm they need), and the chair stops wherever its real braking takes it. Under this ramp the
    command falls ahead of the clamp, so the twists in flight stay near it and the clamp keeps a
    speed to the end. Not a bound on its own: use it under allowed_speed, never in place of it."""
    age = float(odom_age_s)
    lead = in_flight_window(age, resp) + RAMP_LAG_S
    return allowed_speed(remaining_m, age + lead, 0.0, margin_m, v_max, resp)
