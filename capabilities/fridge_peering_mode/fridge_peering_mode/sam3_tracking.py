"""SAM 3 tracking food and drink (track_prompts) on the wrist camera while the user looks around.

Ported from dev's sam3_tracking.py (#62), the session only: no pick handover, no TrackedView.

The SAM 3 node (rammp-perception, object_detection/sam3/rammp_sam3/node.py) runs ONE tracking
session for the whole robot: StartTracking detects every instance of every prompt, then tracks
them on /perception/sam3/object_detections (an ObjectDetections per frame: objects with a stable
instance_id like "food_3"), and every redetect_period_s detects again. A new StartTracking, from
anyone, replaces the session; with SAM 3's leases off (its default) a session runs until
StopTracking.

  TrackingSession  engine-lifetime: wants a session while an action asks for one, renews its lease
                   every RENEW_S (a no-op while SAM 3's leases are off), restarts it when renewing
                   says it is gone (replaced by someone else), and stops it when the action is
                   done. Never blocks a caller.

Read-only: nothing here commands the arm.
"""

from __future__ import annotations

import math
import threading
import time

RENEW_S = 2.0  # renew the lease this often
RESTART_S = 5.0  # a lost session is restarted at most this often
STATE_VISIBLE = 0
DETECTIONS_TOPIC = "/perception/sam3/object_detections"
START, RENEW, STOP = (
    "/perception/sam3/start_tracking",
    "/perception/sam3/renew_tracking",
    "/perception/sam3/stop_tracking",
)


class TrackingSession:
    """The SAM 3 tracking session for food and drink on the wrist camera. Make it in the engine's
    __init__ (its clients and renewal timer live with the engine)."""

    def __init__(self, engine, cfg):
        from rammp_perception_interfaces.srv import RenewTracking, StartTracking, StopTracking
        from rclpy.callback_groups import ReentrantCallbackGroup

        self._log = engine.get_logger()
        self.prompts = [str(p) for p in cfg["track_prompts"]]
        self.topic = cfg["wrist_color_topic"]
        self.threshold = float(cfg["track_sam3_threshold"])
        self.lease_s = float(cfg["track_lease_s"])
        self.redetect_s = float(cfg["track_redetect_s"])
        self.max_objects = int(cfg["track_max_objects"])
        self._lock = threading.Lock()
        self.session_id = 0  # ours, while SAM 3 runs it; 0: none
        self._want = 0  # actions that want it
        self._start_fut = self._renew_fut = None
        self._last_start = -math.inf
        self._next_renew = 0.0
        group = ReentrantCallbackGroup()
        self._types = dict(start=StartTracking, renew=RenewTracking, stop=StopTracking)
        self._clients = {
            name: engine.create_client(t, srv, callback_group=group)
            for (name, t), srv in zip(self._types.items(), (START, RENEW, STOP), strict=False)
        }
        engine.create_timer(1.0, self.tick, callback_group=group)

    # ------------------------------------------------------------------ for actions

    def want(self) -> None:
        """An action wants the session (pair with release()). Starts it if it is not running;
        does not wait for SAM 3's answer (tick() takes it)."""
        with self._lock:
            self._want += 1
            running = self.session_id != 0
        if not running:
            self._send_start()

    def release(self) -> None:
        """An action is done with it. The last one stops the session."""
        with self._lock:
            self._want = max(0, self._want - 1)
            if self._want:
                return
            sid, self.session_id = self.session_id, 0
            # a start still in flight is kept: when SAM 3 accepts it, _poll_start stops it again
            # (dropped, nobody would: with SAM 3's leases off it would run forever)
            self._renew_fut = None
        if sid:
            req = self._types["stop"].Request()
            req.session_id = sid
            self._clients["stop"].call_async(req)  # not waited for
            self._log.info(f"SAM 3 tracking: stopping session {sid}")

    # ------------------------------------------------------------------ the timer

    def tick(self) -> None:
        """1 Hz on the engine's executor: answers, renewals, restarts. Never blocks."""
        self._poll_start()
        now = time.monotonic()
        with self._lock:
            want, sid, renew_fut = self._want, self.session_id, self._renew_fut
        if renew_fut is not None and renew_fut.done():
            self._renew_fut = None
            self._on_renew(sid, renew_fut)
            with self._lock:
                sid = self.session_id
        if not want:
            return
        if sid and self._renew_fut is None and now >= self._next_renew:
            self._next_renew = now + RENEW_S
            req = self._types["renew"].Request()
            req.session_id, req.lease_s = sid, self.lease_s
            self._renew_fut = self._clients["renew"].call_async(req)
        elif not sid and self._start_fut is None and now - self._last_start >= RESTART_S:
            self._log.warning("SAM 3 tracking: no session; starting one")
            self._send_start()

    def _send_start(self) -> None:
        with self._lock:
            if self._start_fut is not None:
                return
            self._last_start = time.monotonic()
            if not self._clients["start"].service_is_ready():  # tick() tries again
                self._log.warning(f"SAM 3 tracking: {START} not available")
                return
            req = self._types["start"].Request()
            req.prompts, req.image_topic = list(self.prompts), self.topic
            req.score_threshold, req.lease_s = self.threshold, self.lease_s
            req.redetect_period_s, req.max_objects = self.redetect_s, self.max_objects
            self._start_fut = self._clients["start"].call_async(req)

    def _poll_start(self) -> bool:
        """Handle a finished StartTracking. True when one was handled."""
        with self._lock:
            fut = self._start_fut
            if fut is None or not fut.done():
                return False
            self._start_fut = None
        try:
            r = fut.result()
        except Exception as exc:  # noqa: BLE001 -- a failed call: the timer retries
            self._log.warning(f"SAM 3 tracking: start failed: {exc!r}")
            return True
        with self._lock:
            if r.accepted and self._want:
                self.session_id = int(r.session_id)
                self._next_renew = time.monotonic() + RENEW_S
            elif r.accepted:  # every action released it meanwhile: stop it again
                req = self._types["stop"].Request()
                req.session_id = int(r.session_id)
                self._clients["stop"].call_async(req)
        if r.accepted:
            self._log.info(
                f"SAM 3 tracking: session {r.session_id} {self.prompts} on "
                f"{self.topic}: {r.message}"
            )
        else:
            self._log.warning(f"SAM 3 tracking: start refused: {r.message}")
        return True

    def _on_renew(self, sid, fut) -> None:
        try:
            r = fut.result()
        except Exception as exc:  # noqa: BLE001 -- try again next time
            self._log.warning(f"SAM 3 tracking: renew failed: {exc!r}")
            return
        if not r.renewed:
            with self._lock:
                if self.session_id == sid:
                    self.session_id = 0
            self._log.warning(
                f"SAM 3 tracking: session {sid} is gone ({r.message}): replaced by "
                f"another StartTracking, or stopped; restarting"
            )

    def shutdown(self) -> None:
        """Engine teardown: stop our session (best effort; with SAM 3's leases off nothing else
        would)."""
        with self._lock:
            self._want = 1
        self.release()
