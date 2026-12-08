"""chair_fence.py: the braking ramp, and a closed loop on a model of the MIB (LOW profile) in which
the node's twists stop at every possible tick and odometry goes stale. From the repo root:

uv run --no-project --with numpy --with pytest python3 -m pytest -q \
    capabilities/fridge_peering_mode/test/test_chair_fence.py
"""

import math

import pytest
from fridge_peering_mode import chair_fence as cf

DT = 0.002  # s, the model's step


def test_allowed_speed_inverts_the_stopping_distance():
    for age in (0.0, 0.04, 0.25):
        for v in (0.01, 0.05, 0.08, 0.15, 0.35):
            d = cf.stopping_distance(v, age)
            assert cf.allowed_speed(d, age) == pytest.approx(v, rel=1e-9)
            assert cf.allowed_speed(d + 0.03, age, margin_m=0.03) == pytest.approx(v, rel=1e-9)


def test_the_worst_case_at_015():
    # 0.15 m/s, fresh odometry (one 50 Hz sample, 0.04 s) and at the loop's stale limit (0.25 s)
    assert cf.MIB_LOW.in_flight_time(0.04) + cf.MIB_LOW.timeout_s == pytest.approx(0.73)
    assert cf.stopping_distance(0.15, 0.04) == pytest.approx(0.1376, abs=5e-4)
    assert cf.stopping_distance(0.15, cf.ODOM_AGE_MAX_S) == pytest.approx(0.1691, abs=5e-4)
    # the approach's own ramp-down (0.08 m/s^2) instead of a clamp: 0.14 m more of braking alone
    slow = cf.ChairResponse(decel_mps2=0.08)
    assert cf.stopping_distance(0.15, 0.04, resp=slow) - cf.stopping_distance(0.15, 0.04) > 0.11


def test_twists_in_flight():
    # braking from 0.15: the faster twists already sent cost distance, and past a point no twist
    # fits (the chair must brake)
    d = cf.stopping_distance(0.08, 0.04, in_flight=0.15)
    assert d > cf.stopping_distance(0.08, 0.04)
    assert cf.allowed_speed(d, 0.04, in_flight=0.15) == pytest.approx(0.08, rel=1e-9)
    assert cf.allowed_speed(cf.stopping_distance(0.0, 0.04, 0.15) - 1e-3, 0.04, 0.15) == 0.0
    assert cf.allowed_speed(0.3, 0.04, in_flight=0.05) == cf.allowed_speed(0.3, 0.04)


def test_zero_at_or_past_the_margin_and_capped():
    assert cf.allowed_speed(0.03, margin_m=0.03) == 0.0
    assert cf.allowed_speed(-0.1) == 0.0
    assert cf.allowed_speed(0.5, odom_age_s=math.nan) == 0.0
    assert cf.allowed_speed(10.0, v_max=0.15) == 0.15
    assert cf.allowed_speed(1e-4) > 0.0


def test_monotone():
    ds = [i * 0.005 for i in range(1, 100)]
    vs = [cf.allowed_speed(d) for d in ds]
    assert all(b > a for a, b in zip(vs, vs[1:], strict=False))
    ages = [0.0, 0.02, 0.1, 0.25, 0.5]
    vs = [cf.allowed_speed(0.15, a) for a in ages]
    assert all(b < a for a, b in zip(vs, vs[1:], strict=False))


class Mib:
    """The chair on the MIB, LOW profile: a twist is picked up on the next 20 ms state tick, the
    planner ramps its speed toward it at `decel`/`accel` (trapezoid), the wheels follow the planner
    `lag` s late (a dead time) and the motor commands go out every 50 ms. 300 ms without a twist:
    target 0. Odometry: the wheels' travel every 20 ms, in 4.6 mm hall steps, arriving `transport`
    s after it was measured."""

    def __init__(self, accel=0.5, decel=0.5, lag=0.30, transport=0.015):
        self.accel, self.decel, self.lag, self.transport = accel, decel, lag, transport
        self.t, self.x, self.v_plan, self.v_motor, self.target = 0.0, 0.0, 0.0, 0.0, 0.0
        self.pending, self.last_twist = None, -1.0
        self.history = []  # (t, motor speed): the wheels play it back `lag` late
        self.odom = (0.0, 0.0)  # (position, received at)
        self._odom_q = []

    def twist(self, v):
        self.pending, self.last_twist = v, self.t

    def wheel_speed(self):
        t0 = self.t - self.lag
        v = 0.0
        for t, vm in self.history:
            if t > t0:
                break
            v = vm
        return v

    def step(self):
        k = round(self.t / DT)
        if k % round(0.02 / DT) == 0:  # the state task
            if self.pending is not None:
                self.target, self.pending = self.pending, None
            if self.last_twist >= 0 and self.t - self.last_twist >= 0.3:
                self.target = 0.0
            self._odom_q.append((self.t + self.transport, math.floor(self.x / 0.0046) * 0.0046))
        a = self.accel if abs(self.target) > abs(self.v_plan) else self.decel
        self.v_plan += max(-a * DT, min(a * DT, self.target - self.v_plan))
        if k % round(0.05 / DT) == 0:  # the motor command
            self.v_motor = self.v_plan
            self.history.append((self.t, self.v_motor))
        self.x += self.wheel_speed() * DT
        self.t += DT
        while self._odom_q and self._odom_q[0][0] <= self.t:
            at, x = self._odom_q.pop(0)
            self.odom = (x, at)


# odometry's error the margin covers in the model: a hall step (4.6 mm, the reading floored) and
# 15 ms of transport the node doesn't see (it ages odometry from its arrival)
MARGIN = 0.01


def drive(fence, mib, resp=cf.MIB_LOW, margin=MARGIN, last_tick=None, stale=None, v_user=0.15):
    """The node: a twist every 50 ms, min(v_user, allowed_speed(fence - odometry)) with the twists
    sent over the last IN_FLIGHT_S in flight, sped up at the MIB's 0.5 m/s^2 at most and cut at
    once. Its twists end after `last_tick` (it died); odometry is frozen over `stale` (t0, t1).
    Returns where the chair stopped."""
    cmd, tick = 0.0, 0
    frozen = None
    sent = []  # (t, v)
    while mib.t < 8.0:
        if round(mib.t / DT) % round(cf.TWIST_PERIOD_S / DT) == 0 and (
            last_tick is None or tick <= last_tick
        ):
            odom = mib.odom
            if stale and stale[0] <= mib.t < stale[1]:
                frozen = frozen or odom
                odom = frozen
            age = mib.t - odom[1]
            sent = [(t, v) for t, v in sent if t > mib.t - cf.IN_FLIGHT_S]
            in_flight = max([v for _, v in sent], default=0.0)
            allowed = cf.allowed_speed(fence - odom[0], age, in_flight, margin, v_user, resp)
            cmd = min(allowed, cmd + 0.5 * cf.TWIST_PERIOD_S)
            sent.append((mib.t, cmd))
            mib.twist(cmd)
            tick += 1
        mib.step()
    return mib.x


@pytest.mark.parametrize("fence", [0.05, 0.10, 0.15, 0.30])
def test_never_past_the_fence_whenever_the_twists_stop(fence):
    worst = -math.inf
    for last in range(0, 80):
        x = drive(fence, Mib(), last_tick=last)
        worst = max(worst, x - fence)
    assert worst <= 0.0, f"{worst * 1000:.1f} mm past the fence"
    x = drive(fence, Mib())  # the node alive to the end: it closes in
    assert fence - MARGIN - 0.02 < x <= fence


@pytest.mark.parametrize("decel", [0.5, 0.4])
def test_never_past_with_stale_odometry_and_the_assumed_decel(decel):
    # the chair brakes only as hard as the ramp assumes (0.4), and odometry freezes for the loop's
    # stale limit at every phase of the drive, the node dying as it thaws
    fence = 0.15
    for t0 in [i * 0.1 for i in range(0, 20)]:
        for last in (None, round((t0 + cf.ODOM_AGE_MAX_S) / cf.TWIST_PERIOD_S)):
            x = drive(
                fence,
                Mib(decel=decel),
                last_tick=last,
                stale=(t0, t0 + cf.ODOM_AGE_MAX_S),
            )
            assert x <= fence, f"stale from {t0:.1f} s: {(x - fence) * 1000:.1f} mm past"


def test_a_slow_ramp_down_overruns():
    # why the ramp must be a clamp: the same loop, its command lowered at 0.08 m/s^2 (the
    # approach's base_accel) instead of at once, runs past a 0.15 m fence
    mib, cmd, fence = Mib(), 0.0, 0.15
    while mib.t < 8.0:
        if round(mib.t / DT) % round(cf.TWIST_PERIOD_S / DT) == 0:
            allowed = cf.allowed_speed(fence - mib.odom[0], mib.t - mib.odom[1], 0.15, MARGIN, 0.15)
            cmd = max(min(allowed, cmd + 0.5 * cf.TWIST_PERIOD_S), cmd - 0.08 * cf.TWIST_PERIOD_S)
            mib.twist(cmd)
        mib.step()
    assert mib.x > fence
