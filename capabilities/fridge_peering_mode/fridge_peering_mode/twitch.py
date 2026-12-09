"""The pan's twitches: while the feed pans the scan photo from item to item, the arm turns the
wrist camera a few degrees toward the selected item, so the user sees the robot "look" at each
one (Alex, 12-08: "perceived like we are quickly planning around between them all").

  prepare  after the scan, for each item: the camera turned about its own centre from the
           look-at toward the item, TWITCH_FRACTION of the way and at most pan_twitch_max_deg,
           level (poses.look_at: no roll), as joints by the local IK (kin, from the look-at's
           end: a few degrees on the same branch). Each goal checked once by cuRobo
           (plan_to_joints from the look-at's end, with the fridge's boxes in its world): an item
           whose goal it refuses gets no twitch.
  aim      on a selection change: the newest selection is the target (latest wins; never a
           backlog). A worker thread sends one short min-jerk joint trajectory from the measured
           joints to it (no planning, so the arm starts within one driver round trip); a newer
           selection cancels the move in flight (its monitor) and the worker starts the next
           from where the arm stopped.
  hold     the camera stays turned toward the selection (no return to centre): its pointing
           then matches what the feed shows. With pan_live the feed is the live frame, the boxes
           and the crop reprojected on it every frame (shelf_io.ShelfFeed.live), so the twitch
           shows; without it (or a stale frame) the scan photo.
  centre   home() and grab() first stop the worker and return the arm to the look-at's end
           joints (the same short move), so the exit's reverse starts where the look-at ended.

Every move is between configurations within a few degrees of the look-at's end, each checked by
cuRobo; the straight joint line between two of them stays within that neighbourhood.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np
import rammp_arm

from . import poses

TWITCH_FRACTION = 0.3  # of the way from the look-at's axis to the item
MIN_S = 0.3  # the shortest twitch
JOINT_SPEED_RAD_S = 0.6  # the fastest joint's peak in a twitch (about half the wrist's limit)
MAX_JOINT_RAD = math.radians(15.0)  # a goal turning a joint further than this is refused
POINTS = 12
CANCEL_BEFORE_END_S = 0.1  # a newer selection lets a move this close to its end finish


def turn_toward(z0, d, angle) -> np.ndarray:
    """Unit vector `angle` rad from unit z0 toward unit d (on the great circle)."""
    z0, d = np.asarray(z0, dtype=float), np.asarray(d, dtype=float)
    perp = d - float(d @ z0) * z0
    n = float(np.linalg.norm(perp))
    if n < 1e-9:
        return z0.copy()
    return math.cos(angle) * z0 + math.sin(angle) * perp / n


def min_jerk(q0, q1, duration: float, points: int = POINTS):
    """[(t, q, qd)] from q0 to q1 in `duration` s, at rest at both ends."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    d = q1 - q0
    out = []
    for k in range(points + 1):
        s = k / points
        e = 10 * s**3 - 15 * s**4 + 6 * s**5
        de = (30 * s**2 - 60 * s**3 + 30 * s**4) / duration
        out.append((s * duration, q0 + e * d, de * d))
    return out


def duration_for(q0, q1, camera_rad: float, speed_rad_s: float) -> float:
    """A twitch's time: the camera turn at speed_rad_s on average, at least MIN_S, and long
    enough that no joint's min-jerk peak (1.875 x its average) passes JOINT_SPEED_RAD_S."""
    dq = float(np.max(np.abs(np.asarray(q1, float) - np.asarray(q0, float))))
    return max(MIN_S, camera_rad / max(speed_rad_s, 1e-6), 1.875 * dq / JOINT_SPEED_RAD_S)


def same_branch(q, q_ref) -> np.ndarray:
    """q with each continuous joint moved by whole turns to within half a turn of q_ref."""
    q = np.asarray(q, dtype=float).copy()
    c = rammp_arm.CONTINUOUS
    q[c] -= 2 * np.pi * np.round((q[c] - np.asarray(q_ref, dtype=float)[c]) / (2 * np.pi))
    return q


class Twitcher:
    """The twitches of one shelf-view run (see the module note)."""

    def __init__(self, arm, lv, cfg, q_centre, log, up):
        self._arm, self._lv, self._log = arm, lv, log
        self.max = math.radians(float(cfg["pan_twitch_max_deg"]))
        self.speed = math.radians(float(cfg["pan_twitch_speed"]))
        self.q_centre = np.asarray(q_centre, dtype=float).copy()
        self._T0 = lv.cameras(self.q_centre)[0]
        self._up = np.asarray(up, dtype=float)
        self.goals = {}  # item_id -> (joints, camera turn rad)
        self._cond = threading.Condition()
        self._want = None  # the newest target: item_id, or "" for the centre
        self._asked = 0.0  # when it was asked for (monotonic)
        self._at = ""  # where the arm was last sent ("" the centre)
        self._closed = False
        self._thread = None
        self.fired = []  # (item_id, seconds from aim() to the driver's first feedback or None)

    # ---------------------------------------------------------------- after the scan

    def prepare(self, items, background: bool = False) -> None:
        """Each item's twitch goal, checked by cuRobo; logged in one line. `background`: in the
        twitch's own thread (snorlax 12-09: five cuRobo checks held the first row back 2.9-4.1 s
        at load); goals arrive one by one (aim() at an item without one yet does nothing), and
        stop() ends the checks between two items."""
        if background:
            self._thread = threading.Thread(
                target=self._prepare, args=(items, True), name="pan_twitch", daemon=True
            )
            self._thread.start()
            return
        self._prepare(items, False)

    def _prepare(self, items, in_thread: bool) -> None:
        t0 = time.monotonic()
        p, z0 = self._T0[:3, 3], self._T0[:3, 2]
        skipped = []
        for item in items:
            if self._closed:
                return
            d = np.asarray(item.center, dtype=float) - p
            if float(np.linalg.norm(d)) < 1e-3:
                continue
            d = d / np.linalg.norm(d)
            angle = min(TWITCH_FRACTION * math.acos(max(-1.0, min(1.0, float(d @ z0)))), self.max)
            T = np.eye(4)
            try:
                T[:3, :3] = poses.look_at(p, p + turn_toward(z0, d, angle), self._up)
            except ValueError as exc:
                skipped.append(f"{item.item_id} ({exc})")
                continue
            T[:3, 3] = p
            q, why = self._lv.goal(T, self.q_centre)
            if q is None:
                skipped.append(f"{item.item_id} ({why})")
                continue
            if float(np.max(np.abs(q - self.q_centre))) > MAX_JOINT_RAD:
                skipped.append(f"{item.item_id} (a joint turns too far)")
                continue
            plan = self._arm.plan_to_joints(q, self.q_centre)
            if not plan.success:
                skipped.append(f"{item.item_id} (cuRobo: {str(plan.message).strip()})")
                continue
            self.goals[item.item_id] = (q, angle)
        turns = [math.degrees(a) for _, a in self.goals.values()]
        self._log.info(
            f"pan twitch: {len(self.goals)} of {len(items)} item(s) in "
            f"{time.monotonic() - t0:.2f} s"
            + (f", camera turns {min(turns):.1f}-{max(turns):.1f} deg" if turns else "")
            + (f"; none for {', '.join(skipped)}" if skipped else "")
        )
        if not self.goals:
            return
        if in_thread:
            self._run()
            return
        self._thread = threading.Thread(target=self._run, name="pan_twitch", daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- while choosing

    def aim(self, item_id) -> None:
        """Turn toward `item_id` (None or unknown: nothing). Never blocks."""
        if item_id not in self.goals:
            return
        with self._cond:
            if self._closed or self._want == item_id:
                return
            self._want = item_id
            self._asked = time.monotonic()
            self._cond.notify_all()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._closed and (self._want is None or self._want == self._at):
                    self._cond.wait(0.5)
                if self._closed:
                    return
                want, asked = self._want, self._asked
            try:
                self._move(want, asked)
            except Exception as exc:  # noqa: BLE001 -- a cancel, the action's end: stop twitching
                self._log.warning(f"pan twitch: stopped ({exc!r})")
                with self._cond:
                    self._closed = True
                return

    def _move(self, want, asked=None, cancellable=True) -> None:
        q_goal, angle = self.goals[want] if want else (self.q_centre, 0.0)
        q_now = np.asarray(self._arm.raw_joints(), dtype=float)
        q_goal = same_branch(q_goal, q_now)
        if float(np.max(np.abs(q_goal - q_now))) > 2 * MAX_JOINT_RAD:
            raise RuntimeError("the arm is not near the look-at's end: no twitch")
        cam_turn = abs(angle - (self.goals[self._at][1] if self._at in self.goals else 0.0))
        dur = duration_for(q_now, q_goal, max(cam_turn, self.max / 4), self.speed)
        t_start = time.monotonic()
        first = []

        def feedback(_):
            if not first:
                first.append(time.monotonic())

        def newer():
            with self._cond:
                changed = self._want != want or self._closed
            return changed and time.monotonic() - t_start < dur - CANCEL_BEFORE_END_S

        res = self._arm.execute_joint_trajectory(
            list(rammp_arm.JOINTS),
            min_jerk(q_now, q_goal, dur),
            feedback=feedback,
            monitor=newer if cancellable else None,
        )
        self._at = want
        if asked is not None:
            self.fired.append((want, (first[0] - asked) if first else None))
        if res.error_code != 0 and not (cancellable and newer()):
            self._log.info(f"pan twitch to {want or 'the centre'}: ended {res.error_code}")

    # ---------------------------------------------------------------- the end

    def stop(self) -> None:
        """No twitch after this; waits for one in flight to end (its monitor cuts it short)."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def go_to(self, q) -> bool:
        """After stop(): the arm to `q` (the centre or one of the goals, where the move out's
        cached route starts) by the twitch's own short move, when the arm is off it and within
        the twitch's reach of it; True if the arm is there (moved or not). Blocking."""
        q = np.asarray(q, dtype=float)
        if not (any(np.allclose(q, g) for g, _ in self.goals.values())
                or np.allclose(q, self.q_centre)):  # fmt: skip
            return False
        q_now = np.asarray(self._arm.raw_joints(), dtype=float)
        if float(np.max(np.abs(same_branch(q, q_now) - q_now))) > 2 * MAX_JOINT_RAD:
            return False
        want = next((k for k, (g, _) in self.goals.items() if np.allclose(q, g)), "")
        self._at = "?"
        self._move(want, cancellable=False)
        return True

    def centre(self) -> None:
        """Stop twitching and return the arm to the look-at's end joints (blocking)."""
        self.stop()
        q_now = np.asarray(self._arm.raw_joints(), dtype=float)
        off = float(np.max(np.abs(same_branch(self.q_centre, q_now) - q_now)))
        if off > math.radians(0.2):
            self._at = "?"
            self._move("", cancellable=False)
            self._log.info(f"pan twitch: back to the look-at's end ({math.degrees(off):.1f} deg)")
        lat = [v for _, v in self.fired if v is not None]
        if lat:
            lat.sort()
            self._log.info(
                f"pan twitch: {len(self.fired)} twitch(es), selection to first arm feedback "
                f"{1000 * lat[len(lat) // 2]:.0f} ms median, {1000 * lat[-1]:.0f} ms max"
            )
