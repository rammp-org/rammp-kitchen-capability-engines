"""Shelf view's joystick: the HMI stick as a coarse selector (docs/shelf_view.md, "Gestures").

The HMI publishes x, y in [-1, 1] at 30 Hz (x + right, y + forward, which is up in shelf view),
from a circular gate (a full diagonal is ~0.71 on each axis) after its own 0.10 deadzone. The pilot
cannot press the stick button, so the stick alone must select and exit (R4).

    flick   a step fires on the push, when the dominant axis crosses `fire`; the stick re-arms
            only once it is back under `rearm` on both axes. No auto-repeat while held.
    exit    a push toward a side with no next item (left of the leftmost item, up past the top
            row, ...) starts a countdown instead; held that way `exit_hold_s`, it exits. Letting
            go, another direction or a dropped sample cancels it.
    centred the stick within `centred_max` of centre for `centred_s`, continuously: required
            before driving is handed back (R5).

Pure: samples and monotonic times in, events out. No ROS.
"""

import math
from dataclasses import dataclass

LEFT, RIGHT, UP, DOWN = "left", "right", "up", "down"


@dataclass(frozen=True)
class GestureParams:
    fire: float = 0.5  # a step fires when the dominant axis's magnitude crosses this (on the push)
    rearm: float = 0.2  # re-armed once max(|x|, |y|) < rearm; no auto-repeat while held
    exit_hold_s: float = 1.5  # held toward a side with no next item this long: exit
    centred_max: float = 0.05  # radial |(x, y)| at or below this counts as centred
    centred_s: float = 0.5  # centred this long, continuously: centred

    def problems(self) -> list[str]:
        """What is wrong with these values, one line each; empty when they are usable."""
        out = []
        if not 0.0 < self.rearm:
            out.append(f"rearm ({self.rearm}) must be above 0")
        if not self.rearm < self.fire:
            out.append(f"rearm ({self.rearm}) must be under fire ({self.fire})")
        if not self.fire <= 1.0:
            out.append(f"fire ({self.fire}) must be at most 1 (the stick's full deflection)")
        if not self.exit_hold_s > 0.0:
            out.append(f"exit_hold_s ({self.exit_hold_s}) must be above 0")
        if not 0.0 <= self.centred_max:
            out.append(f"centred_max ({self.centred_max}) must be at least 0")
        if not self.centred_max < self.rearm:
            out.append(f"centred_max ({self.centred_max}) must be under rearm ({self.rearm})")
        if not self.centred_s > 0.0:
            out.append(f"centred_s ({self.centred_s}) must be above 0")
        return out


def direction(x: float, y: float, threshold: float) -> str | None:
    """The dominant axis's direction (x>0 RIGHT, x<0 LEFT, y>0 UP, y<0 DOWN) if that axis's
    magnitude is >= threshold, else None. A tie |x| == |y| goes to the y axis."""
    if abs(y) >= abs(x):
        m, d = abs(y), (UP if y > 0 else DOWN)
    else:
        m, d = abs(x), (RIGHT if x > 0 else LEFT)
    if m == 0.0 or m < threshold:
        return None
    return d


@dataclass(frozen=True)
class Event:
    kind: str  # "step" (move the selection that way) or "exit"
    direction: str  # LEFT / RIGHT / UP / DOWN


class StickInput:
    """Shelf view's joystick: stick samples in, step / exit events out."""

    def __init__(self, params: GestureParams = GestureParams()):  # noqa: B008 (frozen)
        self.params = params
        self._armed = True
        self._countdown = None  # (direction, start time) while an exit countdown runs

    @property
    def armed(self) -> bool:
        return self._armed

    def update(self, sample, t: float, can_step) -> Event | None:
        """`sample`: (x, y) or None (no fresh sample: stale or missing joystick). `t`: monotonic
        seconds. `can_step(direction) -> bool`: whether there is a next item/row that way.

        - Armed and the dominant axis crosses `fire`: if can_step(d) -> Event("step", d) and
          disarm; else start the exit countdown toward d (no event) and disarm.
        - While a countdown runs: it continues while direction(x, y, rearm) == its direction;
          reaching exit_hold_s since it started returns Event("exit", d) once (and the countdown
          ends). Any other sample (let go, another direction) cancels it.
        - Re-armed only by a sample with max(|x|, |y|) < rearm.
        - None: no event, cancels a running countdown, does NOT re-arm (a stick held through a
          dropout must not fire again)."""
        p = self.params
        if sample is None:
            self._countdown = None
            return None
        x, y = float(sample[0]), float(sample[1])
        if self._countdown is not None:
            d, t0 = self._countdown
            if direction(x, y, p.rearm) == d:
                if t - t0 >= p.exit_hold_s:
                    self._countdown = None
                    return Event("exit", d)
                return None
            self._countdown = None
        if max(abs(x), abs(y)) < p.rearm:
            self._armed = True
            return None
        if not self._armed:
            return None
        d = direction(x, y, p.fire)
        if d is None:
            return None
        self._armed = False
        if can_step(d):
            return Event("step", d)
        self._countdown = (d, t)
        return None

    def countdown(self, t: float) -> tuple[str, float] | None:
        """(direction, fraction elapsed in [0, 1]) of the running exit countdown, else None (for
        the feed's countdown ring)."""
        if self._countdown is None:
            return None
        d, t0 = self._countdown
        return d, min(1.0, max(0.0, (t - t0) / self.params.exit_hold_s))

    def disarm(self) -> None:
        """Ignore the stick until it is back under `rearm` (called after a row move so a stick
        held during the move does not fire on arrival). Cancels a running countdown."""
        self._armed = False
        self._countdown = None


class Centred:
    """True once the stick has been centred for centred_s, continuously (R5: before driving is
    handed back)."""

    def __init__(self, params: GestureParams = GestureParams()):  # noqa: B008 (frozen)
        self.params = params
        self._since = None  # when the current centred spell started

    def update(self, sample, t: float) -> bool:
        """`sample` (x, y) or None; None or off centre resets the timer."""
        if sample is None or math.hypot(sample[0], sample[1]) > self.params.centred_max:
            self._since = None
            return False
        if self._since is None:
            self._since = t
        return t - self._since >= self.params.centred_s

    def fraction(self, t: float) -> float:
        """0..1 of centred_s held so far (0 when not centred)."""
        if self._since is None:
            return 0.0
        return min(1.0, max(0.0, (t - self._since) / self.params.centred_s))

    def reset(self) -> None:
        self._since = None
