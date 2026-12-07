"""State and wording for lining up with a stationary microwave."""

from math import isfinite, radians

from . import dock_zone

LOOKING = "Looking for the open microwave"
UNSEEN = "The arm cannot see the open microwave. Move the chair in front of it"
FAULT = "The arm's vision is not working. Ask an operator to check the scene camera and detector"
HOLD = "Hold still, checking"
READY = "Ready. Take out the container?"
TIMEOUT = "Time ran out while lining up"
CONFIRM = "take_out"

FIT_WAIT_S = 3.0
FRESH_S = 3.0
LOST_S = 4.0
STEADY_S = 1.0
MIN_SAY_S = 0.75
REVERSE_S = 1.5
ODOM_FRESH_S = 0.5
STILL_LINEAR_M_S = 0.001
STILL_YAW_RAD_S = radians(0.5)


def locate_fault(error):
    """Whether the locator reported missing infrastructure rather than a missing opening."""
    return any(
        marker in str(error)
        for marker in ("not available", "no depth frame", "no TF", "encoding", "px, the depth image", "last reasons: -")
    )


def agrees(first, second, agree_m, agree_deg):
    yaw_delta = (first[2] - second[2] + 180) % 360 - 180
    return max(abs(first[0] - second[0]), abs(first[1] - second[1])) <= agree_m and abs(yaw_delta) <= agree_deg


class ChairStillness:
    """Fresh read-only odometry to distinguish small creep from agreed camera fits."""

    def __init__(self):
        self.sample = None

    def observe(self, now, speed, yaw_rate):
        previous, last_moving = self.sample or (now, float("-inf"))
        moving = (
            not isfinite(speed) or not isfinite(yaw_rate) or speed > STILL_LINEAR_M_S or abs(yaw_rate) > STILL_YAW_RAD_S
        )
        if moving or now - previous > ODOM_FRESH_S:
            last_moving = now
        self.sample = now, last_moving

    def still_since(self, now, since):
        if self.sample is None:
            return False
        observed, last_moving = self.sample
        return now - observed <= ODOM_FRESH_S and last_moving < since


class Guide:
    def __init__(self, start, duration, bounds, agree_m, agree_deg):
        self.deadline = start + duration
        self.bounds = bounds
        self.agree_m, self.agree_deg = agree_m, agree_deg
        self.message, self.shown_at = LOOKING, start
        self.last_seen = None
        self.ready_since = None
        self.anchor = None
        self.instruction = None
        self.reverse = None
        self.loss_since = start
        self.last_advice = None
        self.last_status = LOOKING

    def _show(self, message, now):
        if message != TIMEOUT:
            self.last_status = message
        if message != self.message:
            self.message, self.shown_at = message, now
        return self.message

    def update(self, now, pose=None, fault=False, locating=False, *, still=True):
        if now >= self.deadline:
            return self._show(TIMEOUT, now)
        if pose is None:
            if locating and self.last_seen is not None and now - self.last_seen <= FRESH_S:
                return self.message
            self.ready_since = self.anchor = None
            if self.loss_since is None:
                self.loss_since = now
            seen = self.last_seen if self.last_seen is not None else self.loss_since
            if fault and (self.last_seen is None or now - seen >= LOST_S):
                return self._show(FAULT, now)
            if now - seen < LOST_S:
                return self._show(HOLD, now) if self.message == READY else self.message
            self.instruction = self.reverse = None
            return self._show(UNSEEN, now)

        if self.last_seen is not None and now - self.last_seen > FRESH_S:
            self.anchor = self.ready_since = None
        self.last_seen, self.loss_since = now, None
        axis = self.instruction["axis"] if self.instruction else None
        record = dock_zone.assess(pose, self.bounds, prefer_axis=axis)
        if record["inside"]:
            if not still:
                self.anchor = self.ready_since = None
                return self._show(HOLD, now)
            if self.anchor is None or not agrees(self.anchor[1], pose, self.agree_m, self.agree_deg):
                self.anchor, self.ready_since = (now, pose), None
            if now - self.anchor[0] >= STEADY_S:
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
            and self.ready_since <= pressed_at <= self.last_seen + FRESH_S
            and now - self.last_seen <= FRESH_S
            and now < self.deadline
        )

    def timeout_message(self):
        if self.last_status == FAULT:
            return f"{TIMEOUT}. {FAULT}"
        detail = self.last_advice or (UNSEEN if self.last_status == UNSEEN else None)
        return f"{TIMEOUT}. {detail}" if detail else TIMEOUT
