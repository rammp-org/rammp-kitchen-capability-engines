"""The kept look-at sent as soon as the front's frames are captured (Alex 12-09: "Fire the cached
look-at move right after front_measure has captured its frames, as the reviewer proposed, and check
the front before the scan uses it. Hold if they disagree."). Saves the look-at's move, overlapped
with the front's SAM 3 (reviewer-6: the arm idle 2.9 s, then the look-at).

    when     lookat_early, the look-at guarded and levelled and cached (as lookat_cache.py), a
             kept look-at (the node's second run on), and its start checks (lookat_cache.
             why_not_start: the arm at its start, the same speed scale, no joint past
             lookat_max_joint_deg) passing before the front is measured. Otherwise nothing is sent
             early: the look-at after the front, as before.
    fire     front_measure's on_captured (its depth frames in, SAM 3's frame the one after its
             request): on a thread, the camera's start from TF, the move guard's body check of the
             whole path (the chair, the user, the forearm box: nothing of the fridge; its own
             MoveGuard as the session's), then the kept trajectory at the look-at's run scale, a
             monitor stopping it on hold() or a cancel.
    check    node, right after the front: the fridge's boxes on the measured front within
             lookat_cache_tol_m of the kept ones (quick_check), else held at once. SAM 3's frame
             stamped after the frames the move waited for (a busy service): held, the front
             measured again with the arm still. arm_views._scan_lookat, before the scan uses
             the front: lookat_cache.why_not on it, from the move's start (its joints and camera):
             agrees -> the move waited out, nothing planned or sent; disagrees -> held (the
             driver stops the trajectory where it is), back to its start by a guarded cuRobo
             plan on the measured front's world, then the full look-at.
    end      a failure, a refusal or a cancel anywhere in the run: held, waited out (the node's
             finally): the arm still where it stopped.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np

from . import lookat_cache as lc

LABEL = "look at the fridge (sent at the front's capture)"
TF_WAIT_S = 0.5  # the camera's start from TF, on the thread


def lookat_speed_scale(cfg) -> float:
    """arm_views._ArmMoves._lookat_speed_scale's, from the node's cfg."""
    import rammp_arm

    return max(0.01, rammp_arm.GO_TO_SPEED_SCALE * float(cfg["lookat_speed"]))


def why_off(cfg) -> str:
    """'' when the config sends the kept look-at early, else why not."""
    need = ("lookat_early", "lookat_cache", "lookat_level", "approach_enabled")
    off = [k for k in need if not cfg.get(k, False)]
    if cfg.get("scan_mode") != "lookat":
        off.append('scan_mode not "lookat"')
    return ", ".join(f"{k} off" if k in need else k for k in off)


def make(cfg, cache, arm, names, lookup_p0, log, cancelled):
    """(an Early for this run, '') or (None, why not). `arm` a GuardedArm (move_guard.
    session_guard's), `cache` the node's lookat_cache.Cache. Nothing is sent until fire()."""
    from .move_guard import START_TOL_RAD

    why = why_off(cfg)
    if why:
        return None, why
    e = None if cache is None else cache.entry
    if e is None:
        return None, "no look-at kept (the node's first look-at)"
    base = lookat_speed_scale(cfg)
    why = lc.why_not_start(
        e,
        arm.raw_joints(),
        base,
        math.radians(float(cfg["lookat_max_joint_deg"])),
        min(math.radians(float(cfg["lookat_home_tol_deg"])), START_TOL_RAD),
    )
    if why:
        return None, why
    scale, _ = lc.run_scale(e.plan, float(cfg["lookat_joint_speed_rad_s"]), base)
    return Early(arm, e, scale, names, lookup_p0, log, cancelled), ""


class Early:
    """One run's early look-at. `arm` a move_guard.GuardedArm (its own MoveGuard), `entry` the
    node's kept lookat_cache.Entry, `lookup_p0()` the wrist camera's position in arm_mount from TF
    (None when there is none), `cancelled()` the action's."""

    def __init__(self, arm, entry, scale: float, names, lookup_p0, log, cancelled):
        self._arm, self.entry, self.scale, self._names = arm, entry, float(scale), list(names)
        self._lookup_p0, self._log, self._cancelled = lookup_p0, log, cancelled
        self.start_q = np.asarray(entry.plan.q[0], dtype=float).copy()
        self.p0 = None  # the camera before the move (arm_mount)
        self.state = "ready"  # ready, not sent, running, done, held, failed
        self.why = ""
        self.cut_ns = None  # the newest captured depth frame's stamp
        self.sent_at = self.ended_at = None
        self._hold = threading.Event()
        self._decided = threading.Event()
        self._done = threading.Event()
        self._thread = None

    @property
    def sent(self) -> bool:
        """The trajectory went to the driver (the arm may have moved)."""
        return self.sent_at is not None

    def fire(self, cut_ns=None) -> None:
        """front_measure's on_captured: the thread started; returns at once."""
        self.cut_ns = cut_ns
        self._thread = threading.Thread(target=self._run, name="lookat-early", daemon=True)
        self._thread.start()

    def _decide(self, state, why="") -> None:
        self.state, self.why = state, why
        if state == "not sent":
            self._log.info(f"look-at early: not sent ({why}): the look-at after the front")
            self._done.set()
        self._decided.set()

    def _run(self) -> None:
        try:
            p0 = self._lookup_p0()
            if p0 is None:
                return self._decide("not sent", "no TF for the wrist camera")
            q = np.asarray(self.entry.plan.q, dtype=float)
            got = self._arm.guard.measure(q, remember=True)
            if not got.ok:
                return self._decide("not sent", f"the move guard refuses its path: {got.why}")
            if self._hold.is_set() or self._cancelled():
                return self._decide("not sent", self.why or "held before it was sent")
            self.p0 = np.asarray(p0, dtype=float)
            self.sent_at = time.monotonic()
            self._decide("running")
            self._log.info(
                f"look-at early: the kept plan (candidate {self.entry.k}) sent at the front's "
                f"capture, at speed scale {self.scale:.3f}, body-checked at {got.points} points; "
                f"the measured front checks it before the scan uses it"
            )
            stopped = []

            def monitor():
                if self._hold.is_set() or self._cancelled():
                    stopped.append(time.monotonic())
                    return True
                return False

            plan = self.entry.plan
            pts = [(float(t), qq, qd) for t, qq, qd in zip(plan.t, q, plan.qd, strict=True)]
            with self._arm.labelled("plan", LABEL):
                res = self._arm.execute_joint_trajectory(
                    self._names, pts, speed_scale=self.scale, monitor=monitor
                )
            self.ended_at = time.monotonic()
            if stopped:
                self.state = "held"
            elif getattr(res, "error_code", 0) != 0:
                self.state, self.why = "failed", str(getattr(res, "error_string", "")) or "error"
            else:
                self.state = "done"
        except Exception as exc:  # noqa: BLE001 -- the thread's end is the state
            self.state, self.why = "failed", repr(exc)
            self._log.warning(f"look-at early: {exc!r}")
        finally:
            self._decided.set()
            self._done.set()

    def decided(self) -> str:
        """Waits until it is sent or not; its state."""
        if self._thread is None:
            return self.state
        self._decided.wait()
        return self.state

    def hold(self, why: str) -> None:
        """Stop it (the driver holds the arm where it is) or never send it; `why` logged once."""
        self.why = self.why or why
        if self._hold.is_set() or self.state in ("done", "failed", "not sent"):
            return
        self._hold.set()
        if self._thread is not None and self.sent:
            self._log.warning(f"look-at early: held ({why})")

    def wait(self) -> str:
        """Until the move has ended (done, held or failed); its state. Never leaves it running."""
        if self._thread is not None:
            self._done.wait()
        return self.state

    def quick_check(self, boxes, tol_m: float) -> str:
        """The measured front's fridge boxes against the kept plan's (no Level, no TF: the node,
        the moment the front is known); '' or why it disagrees."""
        moved, which = lc.boxes_moved(self.entry.boxes, boxes)
        if moved > tol_m:
            what = which if math.isinf(moved) else f"{which} moved {moved * 100:.1f} cm"
            return f"the fridge's boxes changed ({what}; at most {tol_m * 100:.1f})"
        return ""
