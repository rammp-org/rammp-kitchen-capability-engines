"""Shelf view's ROS side of shelf_view.Io, and the wrist feed it draws on.

  Heartbeat  the action's ctx, its last progress() re-sent every progress_period_s while nothing
             else is: the orchestrator cancels a run silent for 120 s (R6), and a planned move or
             a final notice can block the run's own loop longer than that period.
  RosIo      the joystick (XYTwist on joystick_topic, best effort; a sample older than
             joystick_timeout_s is none), the panel (capability_ui RunUI: Grab, Exit, Stop), the
             base (SharedBase). One thread reads the UI's events for the whole run: Stop cancels
             the run at once (the engine's own cancel: a move in flight stops), Grab and Exit go
             to the session. ~/ui_button (std_msgs/String "grab", "exit" or "stop") does the same
             for a run without the UI (standalone, the twin).
  ShelfFeed  the Screen drawn (annotate.py) on the newest wrist colour frame, or on the Screen's
             still (the digital pan: a scan image, cropped) -- with pan_live, the live frame
             instead, the row's boxes and the crop made on it every frame (pan.live_view), so the
             pan's twitches show; the still when the live frame or its TF is over
             feed_live_max_age_s old or a box the still shows whole leaves it, live again after
             LIVE_RESUME_FRAMES fresh frames in a row -- on the UI's camera feed at
             ui_overlay_hz from its own thread. Items are boxed by projecting their 3D boxes with
             the camera's pose at the frame's stamp (TF; a still's own), so the boxes stay on
             them while the arm moves, with no detection per frame.

Nothing here commands the arm.
"""

from __future__ import annotations

import array
import threading
import time
from collections import deque
from dataclasses import replace

import numpy as np
import rammp_arm

from . import annotate, pan
from . import items as itm
from .shelf_grab import shown_name
from .shelf_view import EXIT, GRAB, SCANNING

STOP_ID = "stop"
BUTTONS = {
    GRAB: {"button_id": GRAB, "label": "Grab"},
    EXIT: {"button_id": EXIT, "label": "Exit"},
}
SCAN_PERIOD_S = 1.5  # one sweep of the scanning line
PAN_EASE_S = 0.25  # the digital pan's ease from one item (or row) to the next
LIVE_RESUME_FRAMES = 2  # pan_live: after the still, this many fresh live frames in a row: live
LIVE_FRAMES = 4  # pan_live: the newest frames kept; the newest TF has reached is shown
LIVE_DEADBAND_PX = 2.0  # pan_live: the crop's target moves only past this (projection noise)
STAGES = ("source", "boxes", "draw", "message", "publish", "total")  # the feed's timed stages
STAGES_LOG_S = 10.0  # the per-stage times logged this often while the feed runs


class Heartbeat:
    """The action's ctx, with its last progress re-sent every period_s while nothing else is."""

    def __init__(self, ctx, period_s: float):
        self._ctx, self._period = ctx, float(period_s)
        self._lock = threading.Lock()
        self._last, self._at = None, time.monotonic()
        self._stop = threading.Event()
        self._thread = None

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def progress(self, phase, pct, message="", pausable=True):
        with self._lock:
            self._last, self._at = (phase, pct, message, pausable), time.monotonic()
        self._ctx.progress(phase, pct, message, pausable)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.wait(0.5):
            with self._lock:
                last, due = self._last, time.monotonic() - self._at >= self._period
            if last is not None and due:
                try:
                    self.progress(*last)
                except Exception:  # noqa: BLE001 -- the goal may have ended under us
                    return


class RosIo:
    """shelf_view's Io on ROS. Make it inside execute(); close() in a finally."""

    def __init__(self, engine, ctx, ui, cfg, base, feed, cancel):
        from rammp_peripheral_interfaces.msg import XYTwist
        from rclpy.qos import qos_profile_sensor_data
        from std_msgs.msg import String

        self._engine, self._ctx, self._ui, self._base, self._feed = engine, ctx, ui, base, feed
        self._log = engine.get_logger()
        self._cancel = cancel
        self.joy_timeout_s = float(cfg["joystick_timeout_s"])
        self.centred_max = float(cfg["centred_max"])
        self.hand_back_s = float(cfg["base_hand_back_timeout_s"])
        self._lock = threading.Lock()
        self._joy = None  # (x, y, monotonic)
        self._buttons = deque()
        self._panel = None
        self._closed = threading.Event()
        # no more panels: set at the hand-back (the orchestrator takes the UI back with the chair:
        # chair 12-08, "RequestUserInput goal rejected ... ui_control was reclaimed") and at close
        self._panels_done = threading.Event()
        sub = engine.create_action_subscription
        # best effort, as the HMI sends it (a reliable subscription would get nothing)
        sub(XYTwist, cfg["joystick_topic"], self._on_joy, qos_profile_sensor_data)
        sub(String, "~/ui_button", self._on_button_topic, 10)
        self._pump = threading.Thread(target=self._pump_ui, name="shelf_ui", daemon=True)
        self._pump.start()

    # ------------------------------------------------------------------ inputs

    def _on_joy(self, msg) -> None:  # on the executor: must never block
        with self._lock:
            self._joy = (float(msg.x), float(msg.y), time.monotonic())

    def _on_button_topic(self, msg) -> None:
        self._button(str(msg.data).strip().lower(), "~/ui_button")

    def _button(self, button_id: str, source: str) -> None:
        if button_id == STOP_ID:
            if not self._ui.user_stopped:
                self._ui.user_stopped = True
                self._log.warning(f"shelf view: Stop ({source}); cancelling the run")
                self._cancel()
        elif button_id in BUTTONS:
            self._log.info(f"shelf view: {button_id} ({source})")
            with self._lock:
                self._buttons.append(button_id)

    def _pump_ui(self) -> None:
        """The only reader of the UI's events while the run lasts. A button ends the panel's goal:
        the panel is sent again so the next one opens."""
        while not self._closed.wait(0.1):
            try:
                event = self._ctx.poll_ui_event()
            except Exception as exc:  # noqa: BLE001 -- keep reading
                self._log.warning(f"shelf view: UI event: {exc!r}", throttle_duration_sec=5.0)
                continue
            if event and event.get("type") == "button":
                self._button(str(event.get("button_id")), "the panel")
                if not self._closed.is_set() and self._panel is not None:
                    self._send(*self._panel, again=True)

    def close(self) -> None:
        """Stop reading the UI's events (before a final notice reads them itself) and sending
        panels."""
        self._panels_done.set()
        self._closed.set()
        self._pump.join(timeout=2.0)

    # ------------------------------------------------------------------ shelf_view.Io

    now = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)

    def checkpoint(self) -> None:
        self._ctx.checkpoint()

    def progress(self, phase, pct, message) -> None:
        self._ctx.progress(phase, pct, message)

    def stick(self):
        with self._lock:
            joy = self._joy
        if joy is None or time.monotonic() - joy[2] > self.joy_timeout_s:
            return None
        return joy[0], joy[1]

    def button(self):
        with self._lock:
            return self._buttons.popleft() if self._buttons else None

    def base_lost(self) -> str:
        return self._engine.fpm_base_lost()

    def show(self, screen) -> None:
        if self._feed is not None:
            self._feed.set(screen)
        # the bar in 5% steps: a panel update per step, not per frame
        bar = None if screen.progress is None else round(min(max(screen.progress, 0.0), 1.0) * 20) / 20
        panel = (screen.panel, tuple(screen.buttons), bar)
        if screen.panel and panel != self._panel:
            self._panel = panel
            self._send(*panel)

    def _send(self, text, buttons, bar=None, again=False) -> None:
        from capability_ui import STOP

        if self._panels_done.is_set():
            return

        # bar: the panel's progress bar (a 0-1 fraction: the UI's ProgressBar.Percent)
        progress = None if bar is None else {"phase": "drive", "pct": float(bar), "pausable": False}
        self._ui.send(text, [BUTTONS[b] for b in buttons] + [STOP], progress)

    def info(self, msg) -> None:
        self._log.info(msg)

    def warn(self, msg) -> None:
        self._log.warning(msg)

    def hand_back(self) -> str:
        if self._base is None:
            return "base_shared is off: nothing to hand back"

        def ready():  # still centred (or no fresh sample: the MIB may stop sending in IDLE)
            s = self.stick()
            return s is None or (s[0] ** 2 + s[1] ** 2) ** 0.5 <= self.centred_max

        self._panels_done.set()  # the hand-back's ENABLE gives the UI back with the chair
        return self._engine.fpm_hand_back(ready, self._ctx.cancelled, self.hand_back_s)


# ------------------------------------------------------------------ the feed


def image_array(msg):
    """(H x W x 3 uint8, bgr) of an rgb8 / bgr8 image, (H x W uint8, False) of mono8, else
    (None, False)."""
    enc = msg.encoding.lower()
    h, w = int(msg.height), int(msg.width)
    if enc in ("rgb8", "bgr8"):
        a = np.frombuffer(bytes(msg.data), np.uint8).reshape(h, msg.step)[:, : w * 3]
        return a.reshape(h, w, 3), enc == "bgr8"
    if enc == "mono8":
        return np.frombuffer(bytes(msg.data), np.uint8).reshape(h, msg.step)[:, :w], False
    return None, False


class ShelfFeed:
    """The wrist camera with the Screen drawn on it, on the UI's camera feed. start() once inside
    execute(), stop() in a finally."""

    def __init__(self, engine, ctx, cfg, tf, front):
        self._engine, self._ctx, self._tf, self._front = engine, ctx, tf, front
        self._log = engine.get_logger()
        self._hz = float(cfg["ui_overlay_hz"])
        self._live = bool(cfg["pan_live"])
        self._max_zoom, self._margin = float(cfg["pan_max_zoom"]), float(cfg["pan_margin"])
        self._frames = deque(maxlen=LIVE_FRAMES)  # the newest colour frames (pan_live)
        # an old live frame drawn with its own pose is self-consistent; the still jumps by the
        # twitch angle: hold the live frame up to this old (the 10 Hz stream has 0.5 s gaps)
        self._max_age = float(cfg.get("feed_live_max_age_s", 1.0))
        self._live_on = None  # whether the last still screen was drawn on the live frame
        self._resume = []  # after falling back: the fresh frames seen since, in a row
        # the frame's shape and size (RammpUI shows the feed in a square panel, cropping the rest)
        self._aspect = float(cfg.get("ui_overlay_aspect", 1.0)) or None
        self._height = int(cfg.get("ui_overlay_height_px", 720)) or None
        self._topics = (cfg["wrist_color_topic"], cfg["wrist_camera_info_topic"])
        self._lock = threading.Lock()
        self._image = self._info = self._screen = None
        self._stop = threading.Event()
        self._thread = None
        # the digital pan eased between items and rows; its first frame already moves
        self._tween = pan.CropTween(PAN_EASE_S, lead=1.0 / self._hz if self._hz > 0 else 0.0)
        self._follow = pan.CropFollow(PAN_EASE_S / 3.0, LIVE_DEADBAND_PX)  # the live crop
        self._was_live = False
        self.render_s = deque(maxlen=240)  # the last frames' draw times (s), for the log
        self.stage_s = {k: deque(maxlen=240) for k in STAGES}  # the same, stage by stage
        self._logged = time.monotonic()

    def set(self, screen) -> None:
        with self._lock:
            self._screen = screen

    def start(self) -> None:
        if self._hz <= 0 or self._thread is not None:
            return
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image

        sub = self._engine.create_action_subscription
        sub(Image, self._topics[0], self._on_image, qos_profile_sensor_data)
        sub(CameraInfo, self._topics[1], self._on_info, qos_profile_sensor_data)
        self._ctx.set_overlay_visible(True)
        self._thread = threading.Thread(target=self._run, name="shelf_feed", daemon=True)
        self._thread.start()
        self._log.info(
            f"shelf view's feed on the UI: {self._topics[0]} at {self._hz:g} Hz, frames "
            f"{self._height or 'source'} px tall, aspect {self._aspect or 'source'}, text in "
            f"{annotate.font_name()}"
        )

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._thread = None
        if self.render_s:
            ms = sorted(1000.0 * v for v in self.render_s)
            self._log.info(
                f"shelf view's feed: draw per frame {ms[len(ms) // 2]:.1f} ms median, "
                f"{ms[-1]:.1f} ms max over the last {len(ms)} frames (budget "
                f"{1000.0 / self._hz:.0f} ms at {self._hz:g} Hz)"
            )
            self._log.info(self.stages_line())
        self._ctx.set_overlay_visible(False)

    def stages_line(self) -> str:
        """The last frames' time per stage, median / max ms."""
        parts = []
        for k, v in self.stage_s.items():
            if v:
                ms = sorted(1000.0 * x for x in v)
                parts.append(f"{k} {ms[len(ms) // 2]:.1f}/{ms[-1]:.1f}")
        n = len(self.stage_s["total"])
        return f"shelf view's feed per stage, median/max ms over {n} frames: " + ", ".join(parts)

    def _on_image(self, msg) -> None:  # on the executor: must never block
        with self._lock:
            self._image = msg
            self._frames.append(msg)

    def _on_info(self, msg) -> None:
        with self._lock:
            self._info = msg

    def _run(self) -> None:
        sent, period = None, 1.0 / self._hz
        due = time.monotonic()
        while not self._stop.wait(max(0.0, (due := due + period) - time.monotonic())):
            if time.monotonic() - due > period:  # fell behind (a slow render): no burst after it
                due = time.monotonic()
            with self._lock:
                image, info, screen = self._image, self._info, self._screen
            still = getattr(screen, "still", None)
            if still is None and (image is None or (image is sent and not animated(screen))):
                continue
            sent = image  # an animated screen or a still is drawn every tick
            try:
                t0 = time.monotonic()
                times = {}
                msg = self.frame(image, info, screen, times)
                t1 = time.monotonic()
                self._ctx.publish_overlay_image(msg)
                t2 = time.monotonic()
                times["publish"], times["total"] = t2 - t1, t2 - t0
                self.render_s.append(t2 - t0)
                for k, v in times.items():
                    self.stage_s[k].append(v)
                if t2 - self._logged >= STAGES_LOG_S:
                    self._logged = t2
                    self._log.info(self.stages_line())
            except Exception as exc:  # noqa: BLE001 -- a picture only: never the run's problem
                self._log.warning(f"shelf view's feed: {exc!r}", throttle_duration_sec=10.0)

    def _T_cam_S(self, image):
        from rclpy.time import Time
        from tf2_ros import TransformException

        from .arm_views import tf_matrix

        S, frame = rammp_arm.FRAME, image.header.frame_id
        for t in (Time.from_msg(image.header.stamp), Time()):
            try:
                return tf_matrix(self._tf.lookup_transform(frame, S, t))
            except TransformException:
                continue
        return None

    def _T_at(self, image):
        """T_cam_S at the frame's own stamp, or None when TF has no pose for it (not yet, or no
        longer): never the latest, which would put the boxes where the camera is now."""
        from rclpy.time import Time
        from tf2_ros import TransformException

        from .arm_views import tf_matrix

        try:
            got = self._tf.lookup_transform(
                image.header.frame_id, rammp_arm.FRAME, Time.from_msg(image.header.stamp)
            )
        except TransformException:
            return None
        return tf_matrix(got)

    def _now_ns(self) -> int:
        return int(self._engine.get_clock().now().nanoseconds)

    def source(self, image, info, screen):
        """(the image to draw on, its T_cam_S, its K, its pan.LiveView or None) for the Screen:
        the live `image` (T and K None: from TF and camera_info) without a still; with one, the
        still, or with pan_live the newest live frame TF has reached, its row boxes and crop made
        on it (live())."""
        still = getattr(screen, "still", None)
        if still is None:
            return image, None, None, None
        if self._live:
            got, why = self.live(info, screen)
            if got is None:
                self._resume = []
            elif self._live_on is False:  # on the still: live again after fresh frames in a row
                stamp = stamp_ns(got[0])
                if stamp not in self._resume:
                    self._resume.append(stamp)
                if len(self._resume) < LIVE_RESUME_FRAMES:
                    got, why = None, "waiting for fresh live frames"
            if (got is not None) != self._live_on:  # logged on a change only (it may flap)
                if got is None:
                    self._log.warning(f"shelf view's feed: the scan photo, not live: {why}")
                elif self._live_on is not None:
                    self._log.info("shelf view's feed: live again")
                self._live_on = got is not None
                self._resume = []
            if got is not None:
                return got
        return still.image, still.T_cam_S, still.K, None

    def live(self, info, screen):
        """((frame, T_cam_S, K, pan.LiveView), '') on the newest frame whose stamp TF has a pose
        for, at most feed_live_max_age_s old, or (None, why)."""
        still = screen.still
        with self._lock:
            frames = list(self._frames)
        if not frames or info is None:
            return None, "no live frame or camera_info"
        now = self._now_ns()
        for image in reversed(frames):
            age = (now - stamp_ns(image)) * 1e-9
            if age > self._max_age:
                return None, f"the newest live frame TF has reached is {age:.2f} s old"
            T = self._T_at(image)
            if T is None:
                continue
            w, h = int(image.width), int(image.height)
            K = np.asarray(info.k, dtype=float).reshape(3, 3).copy()
            K[0, :] *= w / float(info.width or w)
            K[1, :] *= h / float(info.height or h)
            view = pan.live_view(
                still, screen.items, screen.selected, self._front, T, K, w, h,
                self._max_zoom, self._margin,
            )  # fmt: skip
            if view.why:
                return None, view.why
            return (image, T, K, view), ""
        return None, f"no TF for any of the last {len(frames)} live frames' stamps"

    def overlay(self, image, info, screen, T=None, K=None, on=None) -> annotate.Overlay:
        """The Screen as annotate's Overlay on this image: the items' boxes projected (with T_cam_S
        T and intrinsics K when given, else TF at its stamp and camera_info), or `on`'s
        ({item_id: box}, already projected)."""
        if screen is None:
            return annotate.Overlay()
        boxes = []
        if on is not None:
            for item in screen.items:
                box = on.get(item.item_id)
                if box is not None:
                    boxes.append(annotate.Box(box, shown_name(item), item.item_id == screen.selected))
            T = K = None
        elif T is None and screen.items and info is not None:
            T = self._T_cam_S(image)
            K = np.asarray(info.k, dtype=float).reshape(3, 3).copy()
            K[0, :] *= image.width / float(info.width or image.width)
            K[1, :] *= image.height / float(info.height or image.height)
        if T is not None and K is not None:
            for item in screen.items:
                box = itm.project_box(item, self._front, T, K)
                if box is not None:
                    boxes.append(annotate.Box(box, shown_name(item), item.item_id == screen.selected))
        return annotate.Overlay(
            boxes=tuple(boxes),
            title=screen.title,
            hints=tuple(screen.hints),
            message=screen.message,
            countdown=screen.countdown,
            scanning=(time.monotonic() % SCAN_PERIOD_S) / SCAN_PERIOD_S
            if screen.phase == SCANNING
            else None,
            crop=screen.crop,
        )

    def frame(self, image, info, screen, times=None):
        """The Screen drawn on `image` (or on its still, see source()), as a new Image (the source's
        header); the source itself when it can't be drawn on. `times`: a dict to put each stage's
        seconds in (STAGES but publish and total)."""
        times = {} if times is None else times
        t = time.monotonic()
        image, T, K, view = self.source(image, info, screen)
        arr, bgr = image_array(image)
        if arr is None:
            return image
        times["source"], t = _lap(t)
        ov = self.overlay(image, info, screen, T, K, None if view is None else view.boxes)
        if screen is not None:
            full = (0, 0, arr.shape[1], arr.shape[0])
            if view is not None:  # live: the crop made on this frame, followed smoothly
                if not self._was_live:
                    self._follow.reset()
                crop = self._follow.at(view.crop, full, arr.shape[:2], time.monotonic())
            else:  # the pan eased on the still (or the live frame without a still)
                if self._was_live:  # back from live: the still's crop shown at once
                    self._tween = pan.CropTween(PAN_EASE_S, lead=self._tween.lead)
                key = (id(getattr(screen, "still", None)), arr.shape[:2])
                crop = self._tween.at(screen.crop, full, key, time.monotonic())
            ov = replace(ov, crop=crop)
        self._was_live = view is not None
        times["boxes"], t = _lap(t)
        out = annotate.render(arr, ov, bgr=bgr, aspect=self._aspect, height=self._height)
        times["draw"], t = _lap(t)
        from sensor_msgs.msg import Image

        msg = Image()
        msg.header = image.header
        msg.height, msg.width = int(out.shape[0]), int(out.shape[1])
        msg.encoding = "bgr8" if bgr else "rgb8"
        msg.is_bigendian = 0
        msg.step = msg.width * 3
        msg.data = image_data(out)
        times["message"], t = _lap(t)
        return msg


def image_data(arr: np.ndarray) -> array.array:
    """An Image's data for `arr`: an array.array('B'), which rclpy's setter takes as it is.
    Given bytes (or a list) it checks every byte in Python: ~60 ms for a 720 x 720 frame on a
    laptop, ~380 ms on the Jetson (the 12-08 chair run's 2.5 fps feed)."""
    data = array.array("B")
    data.frombytes(np.ascontiguousarray(arr).data)
    return data


def _lap(t0):
    t = time.monotonic()
    return t - t0, t


def animated(screen) -> bool:
    """Whether the drawn layer moves by itself (redrawn every tick, not only on a new camera
    frame): the scanning line, the exit countdown, the pan."""
    return screen is not None and (
        screen.phase == SCANNING or screen.countdown is not None or screen.crop is not None
    )


def stamp_ns(image) -> int:
    st = image.header.stamp
    return int(st.sec) * 10**9 + int(st.nanosec)
