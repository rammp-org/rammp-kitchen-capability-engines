"""State and wording for lining up with a stationary microwave."""

from collections import deque
from math import ceil, hypot, isfinite, pi, radians
from statistics import median

from . import dock_zone

LOOKING = "Looking for the open microwave"
UNSEEN = "The arm cannot see the open microwave. Move the chair in front of it"
FAULT = "The arm's vision is not working. Ask an operator to check the scene camera and detector"
HOLD = "Hold still, checking"
READY = "Ready. Take out the container?"
TIMEOUT = "Time ran out while lining up"
CONFIRM = "take_out"

FIT_WAIT_S = 5.0
FRESH_S = 3.0
LOST_S = 4.0
STEADY_S = 1.0
MIN_SAY_S = 0.75
REVERSE_S = 1.5
ODOM_FRESH_S = 0.5
ODOM_START_WAIT_S = 2.0
FIT_ONLY_SPAN_S = 6.0
FIT_ONLY_FRAMES = 3
PAIRING_MISS = "no depth frame or camera_info at SAM3's frame"
PAIRING_MISS_WINDOWS = 3
NO_ODOMETRY = "no chair odometry, judging stillness from the fits"
STILL_WINDOW_S, STILL_M, STILL_DEG = 0.6, 0.005, 1.0  # the open's line-up (#180), 1 deg: parked yaw jitter to 0.72
LARGE_LATERAL_MISS_M = 0.15


def locate_fault(error):
    """Whether the locator reported missing infrastructure rather than a missing opening."""
    reason = str(error).replace(PAIRING_MISS, "")
    return any(
        marker in reason for marker in ("not available", "no depth frame", "no TF", "encoding", "px, the depth image")
    )


def agrees(first, second, agree_m, agree_deg):
    yaw_delta = (first[2] - second[2] + 180) % 360 - 180
    return max(abs(first[0] - second[0]), abs(first[1] - second[1])) <= agree_m and abs(yaw_delta) <= agree_deg


class ChairStillness:
    """Fresh read-only odometry to distinguish small creep from agreed camera fits. The chair is moving while its
    odometry pose changed more than STILL_M or STILL_DEG within the last STILL_WINDOW_S (as the microwave open's
    line-up judges it). The pose, not the twist: on gen_1_5 (12-10) the parked chair's twist read 2.8 cm/s and up to
    7 deg/s on average while its pose moved a median 0.7 mm per 0.6 s, so a twist threshold never saw it still. A crawl
    under about 8 mm/s passes as still; the final fit must still agree with the steady one (agree_m)."""

    def __init__(self):
        self.sample = None
        self._poses = deque()

    def observe(self, now, x, y, yaw):
        previous, last_moving = self.sample or (now, float("-inf"))
        poses = self._poses
        poses.append((now, x, y, yaw))
        while poses[0][0] < now - STILL_WINDOW_S:
            poses.popleft()
        moved = any(
            hypot(x - px, y - py) > STILL_M or abs((yaw - pyaw + pi) % (2 * pi) - pi) > radians(STILL_DEG)
            for _, px, py, pyaw in poses
        )
        if not all(map(isfinite, (x, y, yaw))) or moved or now - previous > ODOM_FRESH_S:
            last_moving = now
        self.sample = now, last_moving

    def available(self, now):
        return self.sample is not None and now - self.sample[0] <= ODOM_FRESH_S

    def still_since(self, now, since):
        return self.available(now) and self.sample[1] < since


class Guide:
    def __init__(self, start, duration, bounds, agree_m, agree_deg, *, back_up_m=0.0):
        self.start = start
        self.deadline = start + duration
        self.fit_periods = deque(maxlen=3)
        self.bounds = bounds
        if not isfinite(back_up_m) or back_up_m < 0:
            raise ValueError("dock_back_up_m must be finite and nonnegative")
        self.back_up_m = back_up_m
        self.repositioning = False
        self.agree_m, self.agree_deg = agree_m, agree_deg
        self.message, self.shown_at = LOOKING, start
        self.last_seen = None
        self.ready_since = None
        self.anchor = None
        self.fit_only = False
        self.steady_frames = 0
        self.instruction = None
        self.reverse = None
        self.loss_since = start
        self.last_advice = None
        self.last_status = LOOKING
        self.pairing_loss = None

    def observe_fit(self, elapsed, asked):
        self.fit_periods.append(elapsed / max(1, asked))
        self.pairing_loss = None

    def locate_problem(self, now, error):
        """Return fault and pending flags for a completed locate window."""
        reason = str(error)
        if reason != PAIRING_MISS and not reason.endswith(f"last reasons: {PAIRING_MISS})"):
            self.pairing_loss = None
            return locate_fault(reason), reason.endswith("last reasons: -)")
        started, misses = self.pairing_loss or (now, 0)
        misses += 1
        self.pairing_loss = started, misses
        fault = misses >= PAIRING_MISS_WINDOWS and now - started >= self.lost_after
        return fault, not fault

    @property
    def fit_period(self):
        return median(self.fit_periods) if self.fit_periods else 0.0

    @property
    def fit_wait(self):
        return max(FIT_WAIT_S, 1.5 * self.fit_period + 0.5)

    @property
    def freshness(self):
        return max(FRESH_S, 2.5 * self.fit_period)

    @property
    def lost_after(self):
        return max(LOST_S, 2 * self.fit_period)

    def steady_agreement(self, first, second):
        if self.fit_only and hypot(first[0] - second[0], first[1] - second[1]) > self.agree_m:
            return False
        return agrees(first, second, self.agree_m, self.agree_deg)

    def _show(self, message, now):
        if message != TIMEOUT:
            self.last_status = message
        if message != self.message:
            self.message, self.shown_at = message, now
        return self.message

    def _assess(self, pose, prefer_axis):
        record = dock_zone.assess(pose, self.bounds, prefer_axis=prefer_axis)
        if self.back_up_m <= 0:
            return record
        lateral, yaw = (record["margins"][axis] for axis in ("lateral_m", "yaw_deg"))
        if lateral >= 0 and yaw >= 0:
            self.repositioning = False
        elif lateral < -LARGE_LATERAL_MISS_M:
            self.repositioning = True
        if not self.repositioning:
            return record

        back = self.bounds[0][1] + self.back_up_m - pose[0]
        record.pop("turn_shift_m", None)
        if back > 0:
            cm = ceil(round(back * 100, 9))
            record.update(axis=0, direction=-1, advice=f"Move the chair back, about {cm} cm")
        elif yaw < 0:
            turn = (pose[2] - sum(self.bounds[2]) / 2 + 180) % 360 - 180
            deg = max(1, round(abs(turn)))
            direction = "left" if turn > 0 else "right"
            record.update(
                axis=2, direction=1 if turn > 0 else -1, advice=f"Turn the chair to the {direction}, about {deg} deg"
            )
        else:
            side = pose[1] - sum(self.bounds[1]) / 2
            cm = max(1, round(abs(side) * 100))
            direction = "to the left" if side > 0 else "to the right"
            record.update(axis=1, direction=1 if side > 0 else -1, advice=f"Move the chair {direction}, about {cm} cm")
        return record

    def update(self, now, pose=None, fault=False, locating=False, *, still=True, fit_only=False, stamp=None):
        if now >= self.deadline:
            return self._show(TIMEOUT, now)
        if pose is None:
            if locating:
                if self.last_seen is None or now - self.last_seen <= self.freshness:
                    return self.message
                self.ready_since = self.anchor = None
                return self._show(HOLD if self.message in (HOLD, READY) else LOOKING, now)
            self.ready_since = self.anchor = None
            if self.loss_since is None:
                self.loss_since = now
            seen = self.last_seen if self.last_seen is not None else self.loss_since
            if fault and (self.last_seen is None or now - seen >= self.lost_after):
                return self._show(FAULT, now)
            if now - seen < self.lost_after:
                return self._show(HOLD, now) if self.message == READY else self.message
            self.instruction = self.reverse = None
            return self._show(UNSEEN, now)

        if fit_only != self.fit_only or (self.last_seen is not None and now - self.last_seen > self.freshness):
            self.anchor = self.ready_since = None
        self.fit_only = fit_only
        self.last_seen, self.loss_since = now, None
        axis = self.instruction["axis"] if self.instruction else None
        if self.repositioning and not still:
            if self.instruction and self.message == self.instruction["advice"]:
                return self.message
            return self._show(HOLD, now)
        record = self._assess(pose, axis)
        if record["inside"]:
            if not still:
                self.anchor = self.ready_since = None
                return self._show(HOLD, now)
            sample_stamp = now if stamp is None else stamp
            if self.anchor is None or not self.steady_agreement(self.anchor[1], pose):
                self.anchor, self.ready_since = (now, pose, sample_stamp), None
                self.steady_frames = 0
            self.steady_frames += 1
            if fit_only:
                steady = self.steady_frames >= FIT_ONLY_FRAMES and sample_stamp - self.anchor[2] >= FIT_ONLY_SPAN_S
            else:
                steady = now - self.anchor[0] >= max(STEADY_S, self.fit_period)
            if steady:
                if self.ready_since is None:
                    self.ready_since = now
                self.instruction = self.reverse = None
                return self._show(READY, now)
            if self.instruction and self.message == self.instruction["advice"] and now - self.shown_at < MIN_SAY_S:
                return self.message
            return self._show(HOLD, now)

        self.anchor = self.ready_since = None
        if self.message == HOLD and now - self.shown_at < MIN_SAY_S:
            return self.message
        key = record["axis"], record["direction"]
        if self.instruction and key == (axis, -self.instruction["direction"]):
            miss = -record["margins"][dock_zone.AXES[axis]]
            if miss < (5 if axis == 2 else 0.05):
                if self.reverse is None or self.reverse[0] != key:
                    self.reverse = key, now
                if now - self.reverse[1] < REVERSE_S:
                    return self._show(HOLD, now)
        else:
            self.reverse = None
            if self.instruction and self.message == self.instruction["advice"] and now - self.shown_at < MIN_SAY_S:
                return self.message
        self.instruction = record
        self.last_advice = record["advice"]
        return self._show(self.last_advice, now)

    def accepts(self, pressed_at, now):
        return (
            self.ready_since is not None
            and self.ready_since <= pressed_at <= self.last_seen + self.freshness
            and now - self.last_seen <= self.freshness
            and now < self.deadline
        )

    def timeout_message(self):
        if self.last_status == FAULT:
            return f"{TIMEOUT}. {FAULT}"
        detail = self.last_advice or (UNSEEN if self.last_status == UNSEEN else None)
        return f"{TIMEOUT}. {detail}" if detail else TIMEOUT
