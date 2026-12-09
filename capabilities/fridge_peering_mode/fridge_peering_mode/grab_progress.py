"""The grab's progress on the feed (reviewer round 3, (b)): a grab must never look stalled.

From the Grab press until the item is carried home the feed (shelf_io.ShelfFeed) stays on the live
wrist camera and draws, over whatever screen the grab shows:

    reticle     a ring on the item (Reach and Grasp; carried, it is in the fingers), projected every
                frame from the camera's pose at that frame's
                stamp (TF), so it grows as the camera closes in. Projected in the engine (one item's
                8 corners: microseconds), drawn in the render worker like every layer: the worker
                only draws, so a live pose costs it nothing (Reticle is a picklable layer).
    the steps   Reach -> Grasp -> Carry, the toolkit's Checklist (done ticks, the current step's
                spinner) at the image's top-left
    the ETA     the current step's time left, the toolkit's WaitPill at the image's foot ("Reach ·
                4 s left"), counting down every frame. Exact (no "~") while a planned trajectory
                runs: its duration as sent (move_guard's check sees every trajectory with its
                seconds; GrabTracker.move). Between trajectories (the grasp's look, IK, its
                force-guarded streams, whose length nobody plans) the step's measured typical
                length less its elapsed time, with "~"; past that, "a moment".

Steps: Reach from the press (the drive-in, if any, and the move out to the pre-look pose); Grasp
from the strategy's first step at the pre-look (base_follow's _grab_phase); Carry from the
gripper's close (the back-off guide: io.show_backoff). While the user backs the chair out the
back-off guide's cm count stands in for the ETA (nobody can plan the user's driving); the carry's
own trajectory brings it back.

A banner ("Resuming…", the toolkit's StatusPill: a SUCCESS tick on slate) shows from the moment a
drive guide's chair stops in its band until the arm's next step starts (at most BANNER_S), so the
hand-over from the user's driving to the arm's motion is never a silent pause.

GrabTracker is the state (thread-safe: the engine's threads write, the feed's thread reads); it
draws nothing. Pure: numpy and the toolkit, no ROS.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from ramms_ui_tools import style
from ramms_ui_tools.parking import StatusPill
from ramms_ui_tools.progress import Checklist, WaitPill
from ramms_ui_tools.render import Z_BOXES

from . import items as itm

REACH, GRASP, CARRY = "reach", "grasp", "carry"
STEP_IDS = (REACH, GRASP, CARRY)
STEPS = ("Reach", "Grasp", "Carry")  # the Checklist's words
# each step's typical length (s), for the parts no trajectory plans: the medians of snorlax 12-09's
# baseline runs (timing/baseline-runs.csv): route_s 17.0; preik_s 9.1 + grasp_moves_s 6.5 + close_s
# 2.0; home_s 6.7. Only used between trajectories: a planned one's own seconds win.
TYPICAL_S = {REACH: 17.0, GRASP: 17.6, CARRY: 6.7}
BANNER_S = 4.0  # "Resuming…" stays at most this long when no step follows
RESUMING = "Resuming…"
Z_RETICLE = Z_BOXES + 1  # over the boxes, under the bands and the pills


@dataclass(frozen=True)
class Reticle:
    """A ring on the grab's target, in SOURCE px (centre, radius), drawn over the image: a yellow
    ring (the selected item's colour: what the arm is going for) on a dark outline, four ticks
    pointing in and a dot at its centre. Not drawn when its centre is off the shown image."""

    center: tuple[float, float]
    radius: float
    z: float = Z_RETICLE

    MIN_R, MAX_R = 18, 300  # px at 720: never a dot, never past the image

    def draw(self, canvas, layout) -> None:
        cx, cy = layout.to_frame(self.center)
        if not layout.in_image((cx, cy)):
            return
        r = float(self.radius) * layout.scale[0]
        r = min(max(r, canvas.px(self.MIN_R)), canvas.px(self.MAX_R))
        t = max(2, canvas.px(4))
        o = t + max(2, canvas.px(3))  # the dark outline, so it reads on white shelves too
        c = (int(round(cx)), int(round(cy)))
        dark, ink = canvas.c(style.DARK_TEXT), canvas.c(style.ROLE_SELECTED)
        tick = max(canvas.px(10), int(r * 0.28))
        segs = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p0 = (int(round(cx + dx * (r + tick * 0.6))), int(round(cy + dy * (r + tick * 0.6))))
            p1 = (int(round(cx + dx * (r - tick * 0.4))), int(round(cy + dy * (r - tick * 0.4))))
            segs.append((p0, p1))
        rr = int(round(r))
        cv2.circle(canvas.img, c, rr, dark, o, cv2.LINE_AA)
        for p0, p1 in segs:
            cv2.line(canvas.img, p0, p1, dark, o, cv2.LINE_AA)
        cv2.circle(canvas.img, c, rr, ink, t, cv2.LINE_AA)
        for p0, p1 in segs:
            cv2.line(canvas.img, p0, p1, ink, t, cv2.LINE_AA)
        d = max(3, canvas.px(6))
        cv2.circle(canvas.img, c, d + max(1, canvas.px(2)), dark, -1, cv2.LINE_AA)
        cv2.circle(canvas.img, c, d, ink, -1, cv2.LINE_AA)


def reticle(item, front, T_cam_S, K, min_z: float = 0.02) -> Reticle | None:
    """The item's Reticle on an image whose camera is at T_cam_S (S to the optical frame) with
    intrinsics K: its centre projected, its radius half the larger side of its projected 3D box
    (or, that close, its half width at its centre's depth). None behind the camera."""
    T = np.asarray(T_cam_S, dtype=float)
    p = T[:3, :3] @ np.asarray(item.center, dtype=float) + T[:3, 3]
    if float(p[2]) < min_z:
        return None
    u = float(K[0, 0] * p[0] / p[2] + K[0, 2])
    v = float(K[1, 1] * p[1] / p[2] + K[1, 2])
    box = itm.project_box(item, front, T, K, min_z)
    if box is not None:
        r = 0.5 * max(box[2] - box[0], box[3] - box[1])
    else:
        r = float(K[0, 0]) * 0.5 * float(item.size[1]) / float(p[2])
    return Reticle((u, v), r)


@dataclass(frozen=True)
class Hud:
    """One moment of the grab's progress, as GrabTracker.hud says it."""

    step: int  # 0 Reach, 1 Grasp, 2 Carry
    spin_s: float  # the current step's elapsed time (the spinners turn with it)
    eta_s: float | None  # the step's time left (None: not shown)
    exact: bool  # eta_s from a planned trajectory alone
    banner: str = ""
    paused: bool = False  # the grab holds (refused at the pre-look): no ETA

    @property
    def eta_text(self) -> str:
        """ "Reach · 4 s left", "Grasp · ~9 s left", "Grasp · a moment", or the step alone."""
        name = STEPS[self.step]
        if self.eta_s is None:
            return name
        if self.eta_s <= 0.0:
            return f"{name} · a moment"
        s = max(1, int(math.ceil(self.eta_s - 1e-6)))
        return f"{name} · {'' if self.exact else '~'}{s} s left"

    def layers(self, eta: bool = True) -> tuple:
        """The Checklist, the ETA pill (unless `eta` is False: a guide's count stands in), the
        banner."""
        out = [Checklist(STEPS, self.step, self.spin_s)]
        if eta and not self.paused:
            out.append(WaitPill(self.eta_text, self.spin_s, show_after_s=math.inf))
        if self.banner:
            out.append(StatusPill(self.banner))
        return tuple(out)


class GrabTracker:
    """See the module's docstring. `clock`: seconds, monotonic (injected in tests)."""

    def __init__(self, typical_s: dict | None = None, clock=time.monotonic):
        self.typical = dict(TYPICAL_S if typical_s is None else typical_s)
        self._clock = clock
        self._lock = threading.Lock()
        self.end()

    # ------------------------------------------------------------ the engine's side

    def end(self) -> None:
        """No grab: nothing drawn."""
        with self._lock:
            self._step = None
            self.item = None
            self._since = 0.0
            self._move = None  # (start, seconds) of the last trajectory sent in this step
            self._banner = None  # (text, until)
            self._paused = False

    @property
    def active(self) -> bool:
        return self._step is not None

    @property
    def current(self) -> str | None:
        """The running step (REACH, GRASP, CARRY), None when no grab runs."""
        step = self._step
        return None if step is None else STEP_IDS[step]

    def begin(self, item=None) -> None:
        """The Grab press: Reach starts (again, after a back out)."""
        self.step(REACH, item)

    def step(self, step: str, item=None) -> None:
        """`step` (REACH, GRASP, CARRY) runs from now; `item`: the target as the arm sees it now
        (moved by the chair's drive-in), kept when None. A step already running goes on (the
        grasp reports each of its phases; a Retry's grasp resumes it) and never goes back except
        to a new Reach (a new press)."""
        i = STEP_IDS.index(step)
        now = self._clock()
        with self._lock:
            if item is not None:
                self.item = item
            resumed, self._paused = self._paused, False
            if self._step is not None and (i == self._step or (0 < i < self._step)):
                if resumed:  # a Retry after the hold: the step's typical time from here
                    self._since, self._move = now, None
                return
            self._step, self._since, self._move = i, now, None
            self._banner = None  # the arm's next step: the banner has done its job

    def move(self, seconds: float, label: str = "") -> None:
        """A trajectory of `seconds` was sent now (move_guard's check, as it is sent)."""
        if not seconds > 0.0 or not math.isfinite(seconds):
            return
        with self._lock:
            if self._step is not None:
                self._move = (self._clock(), float(seconds))
                self._banner = None

    def hold(self) -> None:
        """The grab holds (refused or failed at the pre-look, the user choosing): no ETA."""
        with self._lock:
            self._paused = True

    def banner(self, text: str = RESUMING, seconds: float = BANNER_S) -> None:
        """`text` at the image's top until the next step or trajectory, or `seconds`."""
        with self._lock:
            self._banner = (str(text), self._clock() + float(seconds))

    # ------------------------------------------------------------ the feed's side

    def eta(self, now: float | None = None) -> tuple:
        """(seconds left in the current step or None, exact): a running trajectory's own time
        left; else the step's typical length less its elapsed time (0: "a moment"). Reach's move
        out ends at the pre-look: its time left is the step's (0 once it has arrived). Carry shows
        none until its trajectory (the user is backing the chair out)."""
        now = self._clock() if now is None else now
        with self._lock:
            step, since, move, paused = self._step, self._since, self._move, self._paused
        if step is None or paused:
            return None, False
        if step == 0 and move is not None:  # the move out ends at the pre-look: Reach's end
            return max(0.0, move[0] + move[1] - now), True
        if move is not None and now < move[0] + move[1]:
            left = move[0] + move[1] - now
            rest = self.typical[STEP_IDS[step]] - (now - since)
            return (left, True) if left >= rest else (rest, False)
        if step == 2:
            return None, False
        return max(0.0, self.typical[STEP_IDS[step]] - (now - since)), False

    def hud(self, now: float | None = None) -> Hud | None:
        now = self._clock() if now is None else now
        with self._lock:
            step, since, banner, paused = self._step, self._since, self._banner, self._paused
        if step is None:
            return None
        text = banner[0] if banner is not None and now < banner[1] else ""
        left, exact = self.eta(now)
        return Hud(step, max(0.0, now - since), left, exact, text, paused)


def banner_only(text: str = RESUMING) -> tuple:
    """The banner's layer alone (a guide's "Resuming…" before any grab step: the drive-in)."""
    return (StatusPill(text),)
