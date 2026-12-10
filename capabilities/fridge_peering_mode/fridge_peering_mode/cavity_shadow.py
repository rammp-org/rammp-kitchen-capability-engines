"""The cavity fit (cavity_fit.py) run beside a session, in shadow: it watches the wrist depth,
logs what it would say and records what it saw. Nothing reads its answer: not the front, not the
obstacles, not a grasp. It is here to be compared with the model the run moves on, and to measure
what it costs in the engine's process, before anything is allowed to depend on it.

A thread of its own takes the scanner's wrist depth (the Scanner's subscription: no new one) at
`cavity_shadow_hz`, only while the camera looks into the fridge the run's front describes, and:

  log     one line when it first has a box, when what it stands on changes, and every LOG_S
  record  <cavity_shadow_dir>/<session>/track.jsonl: a header (the front, the configured sizes),
          then a line per frame (the box, its difference from the front's model, the time it took)
          and frame_<n>.npz: the depth (mm), K and the camera's pose of one frame per FRAME_S, at
          most MAX_FRAMES (tools/cavity_replay.py runs the fit over them again)

It restarts when the front it was seeded from has moved (the chair drove, the front was measured
again) and when the tracker says its box is contradicted. An error in it is logged once and never
reaches the run; after MAX_ERRORS in a row it stops itself.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from . import cavity_fit as cf

LOG_S = 3.0
FRAME_S = 1.0
MAX_FRAMES = 60
MAX_ERRORS = 20
COLD_RETRY_S = 2.0
FRONT_MOVED_M = 0.03
FRONT_MOVED_DEG = 3.0


def scanner_grab(scanner, lag: int = 3):
    """grab() on arm_views.Scanner: (depth m, K, T_S_cam, stamp ns) of its wrist depth frame `lag`
    behind the newest (TF has reached its stamp; the depth is aligned to colour, whose frame the
    pose is looked up in), or None."""
    from .arm_views import itm_stamp_ns
    from .items import depth_metres

    def grab():
        with scanner._lock:
            depths, info = list(scanner._depths), scanner._info
            color = scanner._colors[-1] if scanner._colors else None
        if not depths or info is None:
            return None
        msg = depths[max(0, len(depths) - 1 - lag)]
        frame = msg.header.frame_id if color is None else color.header.frame_id
        T = scanner._pose_at(frame, msg.header.stamp)
        depth = depth_metres(msg)
        K = np.asarray(info.k, dtype=float).reshape(3, 3).copy()
        K[0, :] *= depth.shape[1] / float(info.width)
        K[1, :] *= depth.shape[0] / float(info.height)
        return depth, K, T, itm_stamp_ns(msg.header.stamp)

    return grab


class CavityShadow:
    """start() ... stop(). `grab` returns (depth m, K, T_S_cam, stamp ns) or None; `front` is the
    run's front dict, a callable returning it (read every frame: an approach moves it with the
    chair) or None."""

    def __init__(
        self,
        grab,
        front,
        *,
        inner_depth: float,
        inner_width: float,
        hz: float = 5.0,
        out_dir=None,
        log=None,
        session: str | None = None,
    ):
        self._grab, self._log = grab, log
        self._front = front if callable(front) else (lambda: front)
        self.inner_depth, self.inner_width = float(inner_depth), float(inner_width)
        self._period = 1.0 / max(float(hz), 0.1)
        self.tracker = cf.CavityTracker()
        self._dir = None
        if out_dir:
            self._dir = Path(out_dir) / (session or time.strftime("%Y%m%d-%H%M%S"))
        self._stop = threading.Event()
        self._thread = None
        self._stamp = None
        self._seed = None  # the seed the tracker was started on
        self._cold_after = 0.0
        self._logged = (0.0, None)
        self._frames_saved, self._frame_t = 0, 0.0
        self._errors, self._error_kinds = 0, set()
        self.ms, self.cold_ms = [], []
        self.last = None  # the last record written

    # -- the thread

    def start(self) -> CavityShadow:
        self._thread = threading.Thread(target=self._run, name="fpm-cavity-shadow", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._say(self.summary())

    def _run(self) -> None:
        while not self._stop.wait(self._period):
            try:
                self.step()
                self._errors = 0
            except Exception as e:  # noqa: BLE001 -- a shadow must never reach the run
                self._errors += 1
                kind = type(e).__name__
                if kind not in self._error_kinds:
                    self._error_kinds.add(kind)
                    self._say(f"cavity (shadow): {e!r} (logged once; the run is not affected)")
                if self._errors >= MAX_ERRORS:
                    self._say(f"cavity (shadow): {MAX_ERRORS} errors in a row, stopped")
                    return

    def _say(self, text: str) -> None:
        if self._log is not None:
            self._log.info(text)

    # -- one frame

    def step(self):
        """One frame, if there is a new one that looks into the fridge. Returns its record."""
        got = self._grab()
        if got is None:
            return None
        depth, K, T, stamp = got
        if stamp == self._stamp:
            return None
        self._stamp = stamp
        front = self._front()
        seed = None if front is None else cf.seed_from_front(front, self.inner_depth)
        if seed is not None:
            if not cf.looks_in(T, seed):
                return None
            if self.tracker.bank and self._moved(seed):
                self.tracker.reset()
                self.tracker.restarts += 1
        cold, used = not self.tracker.bank, self.tracker.frames
        if cold and time.monotonic() < self._cold_after:
            return None  # the last cold start found no back wall: not every frame
        t0 = time.perf_counter()
        cavity = self.tracker.add(depth, K, T, seed, stamp)
        ms = (time.perf_counter() - t0) * 1e3
        (self.cold_ms if cold else self.ms).append(ms)
        if cold and self.tracker.bank:
            self._seed = seed
        elif cold:
            self._cold_after = time.monotonic() + COLD_RETRY_S
        rec = {
            "stamp_ns": int(stamp),
            "ms": round(ms, 2),
            "cold": cold,
            "used": cold or self.tracker.frames != used,  # false: a view it already had
            "camera": [round(float(v), 4) for v in np.asarray(T, dtype=float)[:3, 3]],
            "restarts": self.tracker.restarts,
            "cavity": None if cavity is None else cavity.to_json(),
        }
        if cavity is not None and front is not None:
            vs = cf.versus_front(cavity, front, self.inner_depth, self.inner_width)
            rec["vs_front"] = {k: round(v, 4) for k, v in vs.items()}
        self._record(rec, depth, K, T)
        self._report(rec)
        self.last = rec
        return rec

    def _moved(self, seed) -> bool:
        if self._seed is None:
            return False
        d = np.hypot(seed[0] - self._seed[0], seed[1] - self._seed[1])
        turn = abs((np.degrees(seed[2] - self._seed[2]) + 180.0) % 360.0 - 180.0)
        return d > FRONT_MOVED_M or turn > FRONT_MOVED_DEG

    def _record(self, rec, depth, K, T) -> None:
        if self._dir is None:
            return
        track = self._dir / "track.jsonl"
        if not track.exists():
            self._dir.mkdir(parents=True, exist_ok=True)
            front = self._front()
            head = {
                "inner_depth": self.inner_depth,
                "inner_width": self.inner_width,
                "front": None
                if front is None
                else {
                    k: [float(v) for v in np.asarray(front[k], dtype=float)]
                    for k in ("origin", "normal")
                },
            }
            track.write_text(json.dumps(head) + "\n")
        now = time.monotonic()
        if self._frames_saved < MAX_FRAMES and now - self._frame_t >= FRAME_S:
            name = f"frame_{self._frames_saved:03d}.npz"
            mm = np.nan_to_num(np.asarray(depth, dtype=float) * 1e3, nan=0.0, posinf=0.0)
            np.savez_compressed(
                self._dir / name,
                depth_mm=np.clip(mm, 0, 65535).astype(np.uint16),
                K=np.asarray(K, dtype=float),
                T=np.asarray(T, dtype=float),
                stamp_ns=np.int64(rec["stamp_ns"]),
            )
            rec["frame"] = name
            self._frames_saved, self._frame_t = self._frames_saved + 1, now
        with track.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def _report(self, rec) -> None:
        c = rec["cavity"]
        state = None if c is None else (c["walls"], c["pinned"], c["hidden"], rec["restarts"])
        now = time.monotonic()
        if state == self._logged[1] and now - self._logged[0] < LOG_S:
            return
        if c is None and self._logged[1] is None and self._logged[0]:
            return  # still nothing: said once
        self._logged = (now, state)
        self._say(describe(rec))

    def summary(self) -> str:
        if not self.ms and not self.cold_ms:
            return "cavity (shadow): no frame looked into the fridge"
        cold = ", ".join(f"{v:.0f}" for v in self.cold_ms) or "none"
        per = (
            f"median {np.median(self.ms):.1f} ms, max {np.max(self.ms):.1f} ms"
            if self.ms
            else "none"
        )
        where = "" if self._dir is None else f"; recorded in {self._dir}"
        return (
            f"cavity (shadow): {len(self.ms)} frames ({per}); cold starts (ms): {cold}; "
            f"restarts {self.tracker.restarts}{where}"
        )


def describe(rec: dict) -> str:
    """A record as one log line."""
    c = rec.get("cavity")
    if c is None:
        return f"cavity (shadow): no back wall found in view ({rec['ms']:.0f} ms)"
    on = c["walls"] if c["walls"] != "none" else "no side wall yet: centre and width not measured"
    text = (
        f"cavity (shadow): back wall ({c['back'][0]:.3f}, {c['back'][1]:+.3f}) yaw "
        f"{c['yaw_deg']:+.1f} deg, width {c['width']:.3f} m ({on}"
        f"{', pinned' if c['pinned'] else ''})"
    )
    if c["hidden"]:
        text += "; HIDDEN: something nearer where its back wall was (an item, or the chair moved)"
    vs = rec.get("vs_front")
    if vs is not None:
        text += (
            f"; the front's model is off by depth {vs['depth'] * 1e3:+.0f} mm, lateral "
            f"{vs['lateral'] * 1e3:+.0f} mm, yaw {vs['yaw_deg']:+.1f} deg, width "
            f"{vs['width'] * 1e3:+.0f} mm"
        )
    return text + f"; {rec['ms']:.1f} ms"


def start(scanner, front, cfg, log) -> CavityShadow:
    """The shadow on a session's Scanner and front (the dict, or a callable returning the one in
    use), from the node's parameters. The sizes it compares with are the ones the obstacles are
    built from (obstacles.py)."""
    wall = float(cfg["obstacle_wall_m"])
    return CavityShadow(
        scanner_grab(scanner),
        front,
        inner_depth=float(cfg["obstacle_body_depth_m"]) - wall,
        inner_width=float(cfg["fridge_width_m"]) - 2.0 * wall,
        hz=float(cfg["cavity_shadow_hz"]),
        out_dir=str(cfg["cavity_shadow_dir"]) or None,
        log=log,
    ).start()
