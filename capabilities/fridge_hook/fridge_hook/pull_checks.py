"""What an open can check about its own grip and door with the feedback it already has (WS11-HOOK2).

Two opt-in checks for every profile (the node's open_grip_check and open_door_angle_check: off, report or stop), and
the Hook pull's retention evidence, which is the same grip watch and always on for that pull:

- GripWatch: the jaws stalled on the bar at the grasp. A bar that leaves them lets them close on: past the grasp
  closure by GRIP_LOST_MARGIN, or onto the empty position they were sent to (`empty`). 2026-11-30 on the chair: the
  side grasp went from 0.79 to 0.98 of full closure 3 s into the pull while the three front grasps stayed within 0.01.
- door_evidence: what the open's own feedback says about the door's angle. Only the hand on the handle measures the
  door, so the pull's angle counts while the grip held. The push after it is reported as planned, never as measured.
  Nothing here sees the door itself.

The real finger joint drops single samples to 0.0 (WS11-REAL1, three of four runs), so the watch reads a 3-sample
median and takes its reference from the grasp reading and its own first two. On the real recordings the held pulls
moved 0.004 of full closure and the slipped one 0.19; the margin here is 0.05 (REAL1 proposes 0.04).

numpy only: no ROS, so the tests import it directly.
"""

import time

import numpy as np

MODES = ("off", "report", "stop")
GRIP_LOST_MARGIN = 0.05  # of full closure (about 4 mm of gap on the 2F-85): more than this past the grasp is a loss
GRIP_LOST_SAMPLES = 2  # consecutive samples, so one bad reading stops nothing
EMPTY_MARGIN = 0.01  # within this of the commanded closure the jaws hold nothing (a partial close: the hook)
ARC_RADIUS_TOL_M = 0.04  # the held point's arc about the hinge: its radius against the door model's
PULL_ANGLE_TOL_DEG = 5.0  # constants.SWING_ANGLE_TOL_DEG


def mode(value, name):
    if value not in MODES:
        raise ValueError(f"{name} must be one of {', '.join(MODES)}, not {value!r}")
    return value


class GripWatch:
    """Polled while the pull runs (the arm client's motion monitor, ~100 Hz; sampled at most every `period_s`).
    `read()`: the gripper's position, 0 open to 1 closed. `closure`: what it read at the grasp. `empty`: the closure
    the jaws were sent to when that is short of 1 (the hook's partial close). `angle()`: the door's angle from the
    hand (deg), for the report. `force()`: the driver's hand force estimate (N), for the report only. Returns True --
    stop the motion -- on a loss when `stop`; else it only records. `quiet_from_deg`: once `angle()` reaches this the
    watch stops judging losses (the hook, most of the way through its pull, where a loose bar stopped opens that went on
    to open the door); a loosening after it is only recorded (`late`)."""

    def __init__(
        self, read, closure, *, stop=False, empty=None, angle=None, force=None, period_s=0.02, quiet_from_deg=None
    ):
        self.read, self.closure, self.stop, self.empty = read, float(closure), stop, empty
        self.angle, self.force, self.period_s = angle, force, period_s
        self.quiet_from_deg, self.quiet_at, self.late = quiet_from_deg, None, None
        self.samples, self.highest, self.lost = 0, 0.0, None
        self.rest_force = self.peak_force = self.peak_force_deg = None
        self._over, self._next = 0, 0.0
        self._latch, self._recent = [float(closure)], []

    def is_empty(self, position):
        return self.empty is not None and position >= self.empty - EMPTY_MARGIN

    def __call__(self):
        now = time.monotonic()
        if now < self._next:
            return bool(self.stop and self.lost)
        self._next = now + self.period_s
        try:
            position = float(self.read())
        except Exception:  # a missed sample is not a lost grip
            return bool(self.stop and self.lost)
        if not np.isfinite(position):
            return bool(self.stop and self.lost)
        if position < self._latch[0] - GRIP_LOST_MARGIN:
            # wider than at the grasp: nothing opens the jaws in a pull, so a bad reading (12-08: 0.000 with the jaws
            # at 0.694 became the reference, and the next good reading read as a loss) -- skipped like a missed one
            return bool(self.stop and self.lost)
        if len(self._latch) < 3:  # the reference: the median of the grasp reading and the first two here
            self._latch.append(position)
            self.closure = float(np.median(self._latch))
        self._recent = [*self._recent[-2:], position]
        position = float(np.median(self._recent))
        self.samples += 1
        self.highest = max(self.highest, position)
        self._sample_force()
        over = position > self.closure + GRIP_LOST_MARGIN or self.is_empty(position)
        self._over = self._over + 1 if over else 0
        if self.lost is None and self.quiet_at is None and self.quiet_from_deg is not None:
            deg = self._angle()
            if deg is not None and np.isfinite(deg) and abs(deg) >= self.quiet_from_deg:
                self.quiet_at = abs(deg)
        if self.lost is None and self._over >= GRIP_LOST_SAMPLES:
            if self.quiet_at is None:
                self.lost = {"closure": position, "door_deg": self._angle()}
            elif self.late is None:
                self.late = {"closure": position, "door_deg": self._angle()}
        return bool(self.stop and self.lost)

    def ignores_end(self):
        """Whether the pull's end skips its own empty-jaws check: the watch had stopped judging (quiet_from_deg) with
        the grip held up to then."""
        return self.lost is None and self.quiet_at is not None

    def _angle(self):
        try:
            return None if self.angle is None else float(self.angle())
        except Exception:
            return None

    def _sample_force(self):
        if self.force is None:
            return
        try:
            value = float(self.force())
        except Exception:
            return
        if not np.isfinite(value):
            return
        if self.rest_force is None:
            self.rest_force = value
        if self.peak_force is None or value > self.peak_force:
            self.peak_force, self.peak_force_deg = value, self._angle()

    @property
    def held(self):
        """The jaws stayed on the bar for the whole pull (and the watch saw enough of it to say so)."""
        return self.lost is None and self.samples >= GRIP_LOST_SAMPLES

    def report(self):
        out = {
            "held": self.held,
            "closure_at_grasp": self.closure,
            "closure_max": self.highest,
            "samples": self.samples,
        }
        if self.lost is not None:
            out["lost"] = self.lost
        if self.quiet_at is not None:
            out["unchecked_from_deg"] = self.quiet_at
        if self.late is not None:
            out["loosened_unchecked"] = self.late
        if self.peak_force is not None:
            out.update(hand_force_rest_n=self.rest_force, hand_force_peak_n=self.peak_force)
            if self.peak_force_deg is not None:
                out["hand_force_peak_door_deg"] = self.peak_force_deg
        return out

    def words(self):
        if self.lost is not None:
            at = (
                ""
                if self.lost["door_deg"] is None
                else f" with the door about {abs(self.lost['door_deg']):.0f} deg open"
            )
            return (
                f"GRIP LOST{at}: the jaws closed from {self.closure:.3f} to {self.lost['closure']:.3f} "
                "(the bar left them)"
            )
        if not self.held:
            return f"grip not verified: only {self.samples} gripper sample(s) during the pull"
        held = (
            f"grip held: jaws {self.closure:.3f} at the grasp, at most {self.highest:.3f} over {self.samples} samples"
        )
        if self.quiet_at is None:
            return held
        late = ""
        if self.late is not None:
            at = "" if self.late["door_deg"] is None else f" at {abs(self.late['door_deg']):.0f} deg"
            late = f"; the jaws loosened{at} ({self.late['closure']:.3f}), not counted"
        return f"{held} (checked to {self.quiet_at:.0f} deg{late})"


def arc_check(fit, radius_m):
    """`fit`: fit_circle's (centre, radius, RMS, span) of the held point's path, or None. Against the door model's
    radius: a consistency check of the hinge parameters, not proof that the door moved (a hand in free air follows
    the planned arc too)."""
    if fit is None:
        return {"fitted": False}
    _, radius, rms, span = fit
    return {
        "fitted": True,
        "radius_m": float(radius),
        "model_radius_m": float(radius_m),
        "rms_m": float(rms),
        "span_deg": float(span),
        "consistent": bool(abs(radius - radius_m) <= ARC_RADIUS_TOL_M),
    }


def door_evidence(want_deg, pull_deg, pull_target_deg, grip, *, pushed_to_deg=None, arc=None):
    """The door's angle as far as the open's own feedback supports it. `pull_deg`: the door from the hand at the end
    of the pull. `grip`: GripWatch.report() of that pull, or None when the grip was not watched. `pushed_to_deg`: the
    angle the push was planned to and ran to the end of, None if there was no push or it stopped. The push is not a
    measurement: its hand stops short of the door it planned on (WS11-HOOK2 rehearsal: planned 93 deg, door at 87.7).
    Returns {verdict, door_deg_min, why, ...}; verdict is
    - ok: the hand held the bar to within PULL_ANGLE_TOL_DEG of `want_deg`;
    - pull_only: the pull is verified to its own target and the push ran to its end, unmeasured;
    - short: the bar was in the jaws but the pull (or a pull with no push after it) ended short;
    - unverified: the grip did not hold, or was not watched."""
    out = {"want_deg": float(want_deg), "pull_deg": float(pull_deg), "arc": arc or {"fitted": False}}
    if pushed_to_deg is not None:
        out["push_planned_deg"] = float(pushed_to_deg)
    if grip is None:
        return {**out, "verdict": "unverified", "door_deg_min": None, "why": "the grip was not watched during the pull"}
    if not grip["held"]:
        return {**out, "verdict": "unverified", "door_deg_min": None, "why": "the grip did not hold through the pull"}
    out["door_deg_min"] = float(pull_deg)
    if pull_deg < pull_target_deg - PULL_ANGLE_TOL_DEG:
        why = f"the pull ended at {pull_deg:.0f} deg of {pull_target_deg:.0f} with the bar in the jaws"
        return {**out, "verdict": "short", "why": why}
    why = f"the hand held the bar to {pull_deg:.0f} deg"
    if pull_deg >= want_deg - PULL_ANGLE_TOL_DEG:
        return {**out, "verdict": "ok", "why": why}
    if pushed_to_deg is None:
        return {**out, "verdict": "short", "why": why + "; nothing pushed it further"}
    why += f"; the push then ran to the end of its plan for {pushed_to_deg:.0f} deg, which nothing measures"
    return {**out, "verdict": "pull_only", "why": why}


def opening_force(force, rest, hinge, held, sign):
    """The hand's force on the door in its opening direction (N), from the driver's estimate of the force ON the hand
    (`force`, arm_mount; WS11-REAL1: the hand's force on the door is its negative) less `rest`, the estimate before
    the jaws closed. `held`: where the hand holds the bar; `sign`: the door's opening sense about +z (DoorFrame.sign).
    Positive while the door resists being opened."""
    r = np.asarray(held, float)[:2] - np.asarray(hinge, float)[:2]
    along = sign * np.array([-r[1], r[0]]) / np.linalg.norm(r)
    return float(-(np.asarray(force, float)[:2] - np.asarray(rest, float)[:2]) @ along)
