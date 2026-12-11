"""Shelf view's ROS side of shelf_view.Io, and the wrist feed it draws on.

  Heartbeat  the action's ctx, its last progress() re-sent every progress_period_s while nothing
             else is: the orchestrator cancels a run silent for 120 s (R6), and a planned move or
             a final notice can block the run's own loop longer than that period.
  RosIo      the joystick (XYTwist on joystick_topic, best effort; a sample older than
             joystick_timeout_s is none), the panel (capability_ui RunUI: Grab, Exit, Stop), the
             base (SharedBase). One thread reads the UI's events for the whole run, at 20 Hz
             (poll_ui_event keeps only the latest: slower and a tap then a button lose the tap):
             Stop cancels the run at once (the engine's own cancel: a move in flight stops), Grab
             and Exit go to the session, a tap on the feed picks the item under it (ShelfFeed.tap)
             for the session. ~/ui_button (std_msgs/String "grab", "exit" or "stop"; with a grab
             held at its pre-look "retry", "adjust" or "back_out") does the same for a run
             without the UI (standalone, the twin). show_drive / show_backoff: the grab
             pipeline's chair guides (drive_guide.py) on the feed and the panel. grab_step /
             grab_move and the screens shown: the grab's progress (grab_progress.GrabTracker:
             Reach -> Grasp -> Carry, the ETA, "Resuming…") for the feed; grab_doing and
             grab_preview what the robot does while the arm is still and the candidate paths it
             tries (reviewer-10); route_badge a word on an item's label before Grab ("drive
             +12 cm": the route cache found it past the reach).
  ShelfFeed  the Screen drawn (annotate.py) on the newest wrist colour frame, or on the Screen's
             still (the digital pan: a scan image, cropped) -- with pan_live, the live frame
             instead, the row's boxes and the crop made on it every frame (pan.live_view), so the
             pan's twitches show; the still when the live frame or its TF is over
             feed_live_max_age_s old or a box the still shows whole leaves it, live again after
             LIVE_RESUME_FRAMES fresh frames in a row -- on the UI's camera feed at
             ui_overlay_hz from its own thread. Items are boxed by projecting their 3D boxes with
             the camera's pose at the frame's stamp (TF; a still's own), so the boxes stay on
             them while the arm moves, with no detection per frame. Drawn by the demo's UI toolkit
             (annotate.py) in a worker process (FeedRenderer, feed_draw_worker): drawn in the
             engine's process, each of the frame's native calls waited for the GIL behind the
             engine's busy threads (the 12-09 chair: 50-60 ms a frame, spikes of 400). A tap maps
             through the layout of the last frame drawn to the item whose box is under it.
             During a grab (set_grab) every frame also carries the grab's progress: the target's
             reticle projected with that frame's camera pose, the steps, the ETA; it is redrawn
             every tick even when the camera's stream pauses, so the feed never looks frozen.
             It starts with the action, before the fridge is measured (say(): "Homing arm…",
             "Measuring fridge…" over the live image and the scan line; set_front() once the
             front is held), so the user sees the camera from the tap.

Nothing here commands the arm.
"""

from __future__ import annotations

import array
import math
import threading
import time
from collections import deque
from dataclasses import replace

import cv2
import numpy as np
import rammp_arm
from ramms_ui_tools import style
from ramms_ui_tools.ros import OVERLAY_STREAM_ID
from ramms_ui_tools.ros import image_array as ros_image_array
from ramms_ui_tools.taps import TapRipple, frame_point

from . import annotate, pan
from . import drive_guide as dg
from . import grab_progress as gp
from . import items as itm
from .safe_cb import safe_callback
from .shelf_grab import route_of, shown_name
from .shelf_view import (
    ADD_OBJ,
    ADJUST,
    BACK_OUT,
    CARRY,
    CHOOSING,
    CONTINUE,
    EXIT,
    EXITING,
    GRAB,
    GRABBING,
    LET_GO,
    PICK,
    RESCAN,
    RETRY,
    SCANNING,
    TILT,
    Screen,
)

STOP_ID = "stop"
BUTTONS = {
    GRAB: {"button_id": GRAB, "label": "Grab"},
    ADD_OBJ: {"button_id": ADD_OBJ, "label": "Add"},
    RESCAN: {"button_id": RESCAN, "label": "Rescan"},
    EXIT: {"button_id": EXIT, "label": "Exit"},
    RETRY: {"button_id": RETRY, "label": "Retry"},
    CONTINUE: {"button_id": CONTINUE, "label": "Continue"},
    ADJUST: {"button_id": ADJUST, "label": "Adjust"},
    BACK_OUT: {"button_id": BACK_OUT, "label": "Back"},
    PICK: {"button_id": PICK, "label": "Pick"},
    CARRY: {"button_id": CARRY, "label": "Carry"},
    TILT: {"button_id": TILT, "label": "Tilt"},
}
SCAN_PERIOD_S = 1.5  # one sweep of the scanning line
PAN_EASE_S = 0.25  # the digital pan's ease from one item (or row) to the next
HELD = "held"  # pipeline.HELD: the grab held at its pre-look, the user choosing
LIVE_RESUME_FRAMES = 2  # pan_live: after the still, this many fresh live frames in a row: live
LIVE_FRAMES = 10  # pan_live: ~1.0 s at 10 Hz (matches feed_live_max_age_s)
LIVE_DEADBAND_PX = 2.0  # pan_live: the crop's target moves only past this (projection noise)
STAGES = ("source", "boxes", "draw", "message", "publish", "total")  # the feed's timed stages
STAGES_LOG_S = 10.0  # the per-stage times logged this often while the feed runs
POLL_S = 0.05  # the UI's events read this often (poll_ui_event keeps only the latest)
READY_TITLE = ""  # keep top bar clean before the session
HOMING = "Homing…"
MEASURING = "Scanning…"
FRIDGE_MODEL = ""
MODEL_TITLE = "Fridge"
TAP_RADIUS_PX = 32.0  # a tap this close to a box (px of the 720 px frame) still picks it
RIPPLE_S = 0.5  # a tap's ripple on the feed (ramms_ui_tools.taps.RIPPLE_S)
WORKER_WAIT_S = 5.0  # the feed's first frames wait this long for the render worker to be up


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
        self._taps = deque()  # item ids picked by taps on the feed
        self._tap_pts = deque(maxlen=8)  # raw (u, v) source-image px taps for 2-tap Add Object
        self._panel = None
        self._guides = dg.Guides(fridge_width_m=float(cfg.get("fridge_width_m", dg.FRIDGE_WIDTH_M)))
        self._guide_said = None
        self._guide_last = None  # the last guide shown (its banner outlives it: clear_guide)
        self.grab = gp.GrabTracker()  # the grab's progress, drawn by the feed
        if feed is not None:
            feed.set_grab(self.grab)
        self._closed = threading.Event()
        # no more panels: set at the hand-back (the orchestrator takes the UI back with the chair:
        # chair 12-08, "RequestUserInput goal rejected ... ui_control was reclaimed") and at close
        self._panels_done = threading.Event()
        sub = engine.create_action_subscription
        # best effort, as the HMI sends it (a reliable subscription would get nothing)
        sub(
            XYTwist,
            cfg["joystick_topic"],
            safe_callback(self._on_joy, self._log, "ros_io.joy"),
            qos_profile_sensor_data,
        )
        sub(
            String,
            "~/ui_button",
            safe_callback(self._on_button_topic, self._log, "ros_io.ui_button"),
            10,
        )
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
        while not self._closed.wait(POLL_S):
            try:
                event = self._ctx.poll_ui_event()
            except Exception as exc:  # noqa: BLE001 -- keep reading
                self._log.warning(f"shelf view: UI event: {exc!r}", throttle_duration_sec=5.0)
                continue
            self.on_event(event)

    def on_event(self, event) -> None:
        """One UI event: a button (the panel is sent again: its goal ended), or a tap on the
        feed."""
        if not event:
            return
        if event.get("type") == "button":
            self._button(str(event.get("button_id")), "the panel")
            if not self._closed.is_set() and self._panel is not None:
                self._send(*self._panel, again=True)
        elif event.get("type") == "image_tapped" and self._feed is not None:
            stream = event.get("stream_id") or OVERLAY_STREAM_ID
            point, size = event.get("tap_point"), event.get("image_size")
            if stream != OVERLAY_STREAM_ID or point is None:
                return
            src_pt = self._feed.tap_source(point, size)
            item_id = self._feed.tap(point, size)
            self._log.info(
                f"shelf view: tap at ({float(point[0]):.0f}, {float(point[1]):.0f}) of {size}: "
                + (item_id or "no item there")
            )
            with self._lock:
                if src_pt is not None:
                    self._tap_pts.append(src_pt)
                if item_id:
                    self._taps.append(item_id)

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

    def tapped(self):
        """The item id the user last tapped on the feed (None: no tap since the last call)."""
        with self._lock:
            got = self._taps[-1] if self._taps else None
            self._taps.clear()
        return got

    def tap_point(self):
        """The (u, v) source-image pixel the user last tapped (None if none since last call)."""
        with self._lock:
            got = self._tap_pts.popleft() if self._tap_pts else None
        return got

    def clear_tap_points(self) -> None:
        with self._lock:
            self._tap_pts.clear()
            self._taps.clear()

    # ------------------------------------------------------------------ the grab's chair guides

    def show_drive(self, target_m: float, now_m: float, panel: bool = True) -> dg.DriveGuide:
        """Step 2: drive until base_link is target_m from the fridge front (now now_m, m along its
        normal). On the feed over the current screen; on the panel (with Stop) when `panel` and
        the words changed. Returns the guide (.there: within tolerance)."""
        return self._show_guide(self._guides.drive(target_m, now_m), panel)

    def show_backoff(
        self, remaining_m: float, fridge_m: float | None = None, panel: bool = True
    ) -> dg.DriveGuide:
        """Step 4: back up remaining_m more before the arm homes (fridge_m: base_link's distance
        from the fridge front, for the map). As show_drive."""
        if self.grab.active:  # the gripper has closed: the grab's Carry
            self.grab.step(gp.CARRY)
        return self._show_guide(self._guides.backoff(remaining_m, fridge_m), panel)

    def clear_guide(self) -> None:
        """No chair guide on the feed (the next show_drive / show_backoff starts afresh). A guide
        that ended on its banner ("Resuming…": the chair stopped in the band) leaves it on the
        feed until the arm's next step or trajectory."""
        last, self._guide_last = self._guide_last, None
        if last is not None and last.banner and self.grab.active:
            self.grab.banner(last.banner)
        self._guides.reset()
        self._guide_said = None
        if self._feed is not None:
            self._feed.set_guide(None)

    # ------------------------------------------------------------------ the grab's progress

    def grab_step(self, step: str, item=None) -> None:
        """The grab's `step` (grab_progress.REACH, GRASP, CARRY) runs from now; `item` the target
        as the arm sees it now (base_follow's hooks)."""
        self.grab.step(step, item)

    def grab_move(self, seconds: float, label: str = "") -> None:
        """A trajectory of `seconds` was sent now (move_guard's check): the ETA counts it down."""
        self.grab.move(seconds, label)

    def grab_doing(self, label: str = "", sweep: bool = False) -> None:
        """What the robot does while the arm is still ("Plotting path…", "Finding blue
        handle…"; `sweep`: the camera is being read), in the grab's pill (GrabTracker.doing)."""
        self.grab.doing(label, sweep)

    def grab_preview(self, pts_S, state, what="path", k=0, n=0, reason="", item_id=None) -> None:
        """A candidate the grab is trying, on the feed (GrabTracker.preview): read-only."""
        self.grab.preview(pts_S, state, what, k, n, reason, item_id)

    def grab_mask(
        self, mask_bool, label: str = "", clipped: bool = False, hold_s: float = 6.0
    ) -> None:
        """Show the generated segmentation mask on the user's live feed (GrabTracker.mask)."""
        self.grab.mask(mask_bool, label=label, clipped=clipped, hold_s=hold_s)

    def grab_risk(self, T_tool_S, risk_boxes=(), label: str = "") -> None:
        """Show (or clear) the 3D gripper collision-risk composite overlay on the live feed."""
        self.grab.set_risk(T_tool_S, risk_boxes=risk_boxes, label=label)

    def grab_target(self, p_grasp_S, p_level_S=None, label: str = "GRASP") -> None:
        """Show (or clear) the 3D grasp target crosshair + push line on the live feed."""
        self.grab.set_target(p_grasp_S, p_level_S=p_level_S, label=label)

    def route_badge(self, item_id=None, text: str = "") -> None:
        """A badge on an item's label before Grab ("drive +12 cm"); item_id None: none left."""
        if self._feed is not None:
            self._feed.set_badge(item_id, text)

    def _track(self, screen) -> None:
        """The grab's progress from the screens: the Grab press (shelf view's GRABBING) starts
        Reach on the selected item; choosing, scanning or letting go ends it; going home ends it
        unless the item is being carried; the grab held at its pre-look pauses the ETA."""
        phase, g = screen.phase, self.grab
        if phase == GRABBING and not g.active:
            sel = next((i for i in screen.items if i.item_id == screen.selected), None)
            g.begin(sel, None if sel is None else route_of(sel))
        elif phase in (CHOOSING, SCANNING, LET_GO) or (phase == EXITING and g.current != gp.CARRY):
            g.end()
        elif phase == HELD:
            g.hold()

    def _show_guide(self, guide, panel: bool):
        self._guide_last = guide
        if self._feed is not None:
            self._feed.set_guide(guide)
        if panel and guide.say != self._guide_said:
            self._guide_said = guide.say
            self._send(guide.sentence, ())
        return guide

    def base_lost(self) -> str:
        return self._engine.fpm_base_lost()

    def show(self, screen) -> None:
        self._track(screen)
        if self._feed is not None:
            self._feed.set(screen)
        # the bar in 5% steps: a panel update per step, not per frame
        bar = (
            None
            if screen.progress is None
            else round(min(max(screen.progress, 0.0), 1.0) * 20) / 20
        )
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
    return ros_image_array(msg)


class FeedRenderer:
    """The feed's drawing in a worker process (ramms_ui_tools.ProcessRenderer), started in the
    background when made (the node's start: the worker takes 0.2-2 s to import), shared by every
    run. `worker` False, or a worker that fails to start or dies: drawn in the calling thread
    (annotate.render) instead, logged once. close() at the node's end (the worker is a daemon:
    it also goes with the process)."""

    def __init__(self, worker: bool = True, log=None):
        import atexit

        self._r = None
        self._lock = threading.Lock()
        self._closed = False
        self._log = log
        self.why = "" if worker else "feed_draw_worker false"
        self._ready = threading.Event()
        self._said = False
        atexit.register(self.close)
        if worker:
            threading.Thread(target=self._start, name="feed_renderer", daemon=True).start()
        else:
            self._ready.set()

    def _start(self) -> None:
        try:
            from ramms_ui_tools import ProcessRenderer

            r = ProcessRenderer(fallback=True)
            if r.alive:
                with self._lock:
                    if self._closed:
                        r.close()
                    else:
                        self._r = r
            else:
                self.why = f"the render worker did not start: {r.fallback_reason}"
        except Exception as exc:  # noqa: BLE001 -- drawn here instead
            self.why = f"the render worker did not start: {exc!r}"
        finally:
            self._ready.set()

    @property
    def in_worker(self) -> bool:
        """Whether frames are drawn in the worker now (False before it is up)."""
        r = self._r
        return r is not None and r.alive

    def render(self, image, overlay, *, bgr, aspect=None, height=None):
        self._ready.wait(WORKER_WAIT_S)
        r = self._r
        if r is not None and r.alive:
            return r.render(image, overlay, bgr=bgr, aspect=aspect, height=height)
        if not self._said and self._log is not None:
            self._said = True
            why = self.why or (r.fallback_reason if r is not None else "not up yet")
            self._log.warning(f"shelf view's feed: drawn in the engine's process ({why})")
        return annotate.render(image, overlay, bgr=bgr, aspect=aspect, height=height)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            r, self._r = self._r, None
        if r is not None:
            r.close()


class InProcess:
    """annotate.render in the calling thread (tests, offline tools)."""

    in_worker = False

    @staticmethod
    def render(image, overlay, *, bgr, aspect=None, height=None):
        return annotate.render(image, overlay, bgr=bgr, aspect=aspect, height=height)


class ShelfFeed:
    """The wrist camera with the Screen drawn on it, on the UI's camera feed. start() once inside
    execute(), stop() in a finally."""

    def __init__(self, engine, ctx, cfg, tf, front):
        self._engine, self._ctx, self._tf, self._front = engine, ctx, tf, front
        self._cfg = cfg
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
        # drawn in the node's render worker (node.py fpm_renderer), else here (tests, tools)
        self._renderer = getattr(engine, "fpm_renderer", None) or InProcess()
        self._sparkles = bool(cfg.get("feed_scan_sparkles", False))
        self._guide = None  # a drive_guide.DriveGuide drawn over the screen (set_guide)
        self._grab = None  # a grab_progress.GrabTracker: the grab's progress (set_grab)
        self._scan_line = False  # golden scan sweep: True only while wrist points at fridge
        self._sweep = False  # the grab's camera being read (its hud): the scan line this frame
        self._badges = {}  # item_id -> a word on its label ("drive +12 cm": set_badge)
        self._ripple = None  # (frame point, hit, monotonic) of the last tap
        self._shown = None  # (Layout, ((item_id, xyxy source px), ...)) of the last frame drawn
        self._last_roll = 0.0  # last valid horizon derotation angle (rad)
        self._last_M_inv = (
            None  # 2x3 inverse affine of the last frame's derotation (for tap_source)
        )
        self._decoded = (None, None, False)  # (source msg, array, bgr): a still decoded once
        self.render_s = deque(maxlen=240)  # the last frames' draw times (s), for the log
        self.stage_s = {k: deque(maxlen=240) for k in STAGES}  # the same, stage by stage
        self._logged = time.monotonic()

    def set(self, screen) -> None:
        with self._lock:
            self._screen = screen

    def set_front(self, front) -> None:
        """The fridge front the items are boxed in (the feed starts before it is measured)."""
        self._front = front

    def set_scanning(self, on: bool) -> None:
        """Turn the golden scan line + sparkles on/off (on only when wrist faces the fridge)."""
        with self._lock:
            self._scan_line = bool(on)

    def say(self, text: str, title: str = READY_TITLE, *, scanning: bool = False) -> None:
        """Before the session (homing, measuring, moving to look-at): the live wrist image and
        `text` in the message pill. Golden scan line runs only when `scanning=True`."""
        with self._lock:
            self._scan_line = bool(scanning)
        self.set(Screen(SCANNING, title=title, message=text))

    def set_badge(self, item_id=None, text: str = "") -> None:
        """A word or two added to `item_id`'s label ("drive +12 cm": the route cache found it past
        the arm's reach, P5(b)); "" removes it; item_id None removes them all."""
        with self._lock:
            if item_id is None:
                self._badges = {}
            elif text:
                self._badges = {**self._badges, str(item_id): str(text)}
            else:
                self._badges = {k: v for k, v in self._badges.items() if k != str(item_id)}

    def set_guide(self, guide) -> None:
        """A chair guide (drive_guide.DriveGuide) drawn over every screen; None: none."""
        with self._lock:
            self._guide = guide

    def set_grab(self, tracker) -> None:
        """The grab's progress (grab_progress.GrabTracker) drawn over every screen while active."""
        self._grab = tracker

    def tap_source(self, tap_point, image_size=None):
        """Map a UI tap_point onto the last rendered source image's (u, v) pixel coordinates."""
        shown = self._shown
        if shown is None:
            return None
        layout, _boxes = shown
        p = layout.to_source(tap_point, image_size)
        if p is None:
            return None
        u, v = float(p[0]), float(p[1])
        m_inv = self._last_M_inv
        if m_inv is not None:
            u, v = (
                float(m_inv[0, 0] * u + m_inv[0, 1] * v + m_inv[0, 2]),
                float(m_inv[1, 0] * u + m_inv[1, 1] * v + m_inv[1, 2]),
            )
        return (u, v)

    def tap(self, tap_point, image_size=None):
        """The item id under a tap on the feed (RammpUI's tap_point in pixels of the frame it
        shows, image_size that frame's (w, h)), or None: mapped through the last frame drawn to its
        source's pixels; the smallest box containing it, else the nearest within a fingertip
        (TAP_RADIUS_PX of the frame). A ripple shows where it landed."""
        shown = self._shown
        if shown is None:
            return None
        layout, boxes = shown
        p = layout.to_source(tap_point, image_size)
        radius = TAP_RADIUS_PX * layout.s / max(layout.scale[0], 1e-9)
        got = None if p is None else pick_box(boxes, p, radius)
        self._ripple = (
            frame_point(layout, tap_point, image_size),
            got is not None,
            time.monotonic(),
        )
        return got

    def start(self) -> None:
        if self._hz <= 0 or self._thread is not None:
            return
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image

        sub = self._engine.create_action_subscription
        sub(
            Image,
            self._topics[0],
            safe_callback(self._on_image, self._log, "shelf_feed.image"),
            qos_profile_sensor_data,
        )
        sub(
            CameraInfo,
            self._topics[1],
            safe_callback(self._on_info, self._log, "shelf_feed.info"),
            qos_profile_sensor_data,
        )
        self._ctx.set_overlay_visible(True)
        self._thread = threading.Thread(target=self._run, name="shelf_feed", daemon=True)
        self._thread.start()
        self._log.info(
            f"shelf view's feed on the UI: {self._topics[0]} at {self._hz:g} Hz, frames "
            f"{self._height or 'source'} px tall, aspect {self._aspect or 'source'}, text in "
            f"{annotate.font_name()}, drawn "
            + ("in the render worker" if self._renderer.in_worker else "in the engine's process")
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
                image, info, screen, guide = self._image, self._info, self._screen, self._guide
            still = getattr(screen, "still", None)
            grabbing = self._grab is not None and self._grab.active
            moving = animated(screen) or guide is not None or grabbing or self._rippling()
            if still is None and (image is None or (image is sent and not moving)):
                continue
            sent = image  # an animated screen or a still is drawn every tick
            try:
                t0 = time.monotonic()
                times = {}
                msg = self.frame(image, info, screen, times)
                if self._stop.is_set():
                    break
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

    def boxes(self, image, info, screen, T=None, K=None, on=None) -> list:
        """[(item, xyxy)]: the Screen's items boxed on this image, projected (with T_cam_S T and
        intrinsics K when given, else TF at its stamp and camera_info), or `on`'s ({item_id:
        box}, already projected)."""
        if screen is None:
            return []
        out = []
        if on is not None:
            for item in screen.items:
                box = on.get(item.item_id)
                if box is not None:
                    out.append((item, box))
            return out
        if T is None and screen.items and info is not None:
            T, K = self._T_cam_S(image), _K(image, info)
        if T is not None and K is not None:
            for item in screen.items:
                box = itm.project_box(item, self._front, T, K)
                if box is not None:
                    out.append((item, box))
        return out

    def overlay(self, image, info, screen, T=None, K=None, on=None, boxes=None) -> annotate.Overlay:
        """The Screen as annotate's Overlay on this image (boxes(): its items' boxes, labelled
        with the grab each gets), with the chair guide and a tap's ripple."""
        if boxes is None:
            boxes = self.boxes(image, info, screen, T, K, on)
        now = time.monotonic()
        layers = ()
        if self._ripple is not None and now - self._ripple[2] < RIPPLE_S:
            xy, hit, t = self._ripple
            layers = (TapRipple(xy, (now - t) / RIPPLE_S, hit, in_frame=True),)
        ov = annotate.Overlay(layers=layers)
        if screen is not None:
            sel, labels = screen.selected, dict(getattr(screen, "labels", ()) or ())
            badges = self._badges
            ov = annotate.Overlay(
                boxes=tuple(
                    annotate.Box(
                        b,
                        labels.get(i.item_id) or badged(shown_name(i), badges.get(i.item_id)),
                        i.item_id == sel,
                    )  # fmt: skip
                    for i, b in boxes
                ),
                title=screen.title,
                hints=tuple(screen.hints),
                message=screen.message,
                countdown=None
                if screen.countdown is None
                else annotate.countdown(*screen.countdown),
                scanning=(now % SCAN_PERIOD_S) / SCAN_PERIOD_S
                if (screen.phase == SCANNING and self._scan_line)
                else None,
                scan_text=annotate.SCANNING_TEXT,
                # gold glints along the edges the line passes: only drawn off the engine's process
                scan_sparkles=self._sparkles and self._renderer.in_worker,
                crop=screen.crop,
                layers=layers,
            )
        guide = self._guide
        return ov if guide is None else guide.apply(ov)

    def grab_layers(self, image, info, T=None, K=None, guide=None) -> tuple:
        """The grab's progress on this image (empty when no grab runs): the target's reticle
        (Reach and Grasp: once carried the item is in the fingers, not where it stood) projected
        with this frame's camera pose (T_cam_S T and K when given, else TF at the
        frame's stamp, else the latest, and camera_info), the steps, the ETA (not while a chair
        guide shows its own count), the banner."""
        g = self._grab
        hud = None if g is None else g.hud()
        if hud is None:
            return ()
        out = list(hud.layers(eta=guide is None))
        item = None if g.current == gp.CARRY else g.item
        paths = hud.path is not None or hud.ghost is not None
        has_risk = hud.risk is not None
        has_target = hud.target is not None
        if (
            item is not None and self._front is not None or paths or has_risk or has_target
        ) and image is not None:
            if T is None and info is not None:
                T, K = self._T_at(image), _K(image, info)
                if T is None:
                    T = self._T_cam_S(image)
            if T is not None and K is not None:
                if item is not None and self._front is not None:
                    r = gp.reticle(item, self._front, T, K)
                    if r is not None:
                        out.insert(0, r)
                # the candidate paths (reviewer-10 §2), projected with this frame's pose
                if hud.ghost is not None:
                    runs = gp.project_path(hud.ghost[0], T, K)
                    if runs:
                        out.insert(0, gp.PathPreview(runs, gp.REJECTED, hud.ghost[1]))
                if hud.path is not None:
                    runs = gp.project_path(hud.path[0], T, K)
                    if runs:
                        out.insert(0, gp.PathPreview(runs, hud.path[1], hud.path[2]))
                if has_risk:
                    rl = gp.gripper_risk_layer(hud.risk[0], hud.risk[1], T, K, hud.risk[2])
                    if rl is not None:
                        out.append(rl)
                if has_target:
                    tl = gp.grasp_target_layer(hud.target[0], hud.target[1], T, K, hud.target[2])
                    if tl is not None:
                        out.append(tl)
        self._sweep = hud.sweep
        return tuple(out)

    def _rippling(self) -> bool:
        r = self._ripple
        return r is not None and time.monotonic() - r[2] < RIPPLE_S

    def model_layer(self, image, info, screen=None, T=None, K=None):
        """3D fridge carcass & ceiling wireframe projected onto this frame, when front is held."""
        if self._front is None or image is None:
            return None
        if T is None and info is not None:
            T, K = self._T_at(image), _K(image, info)
            if T is None:
                T = self._T_cam_S(image)
        if T is None or K is None:
            return None
        prominent = screen is not None and getattr(screen, "title", "") == MODEL_TITLE
        return gp.fridge_model_layer(self._front, self._cfg, T, K, prominent=prominent)

    def frame(self, image, info, screen, times=None):
        """The Screen drawn on `image` (or on its still, see source()), as a new Image (the source's
        header); the source itself when it can't be drawn on. `times`: a dict to put each stage's
        seconds in (STAGES but publish and total)."""
        times = {} if times is None else times
        t = time.monotonic()
        image, T, K, view = self.source(image, info, screen)
        arr, bgr = self._decode(image)
        if arr is None:
            return image
        # Always keep the displayed wrist image horizon-level even as the gripper rolls:
        # rotate the image around the camera principal point (filling exposed corners with RAMMP's
        # blue backdrop) and apply the matching optical-Z roll to T_cam_S so every 3D overlay
        # (boxes, fridge wireframe, reticle, grasp crosshair) stays pixel-locked.
        if T is None and info is not None:
            T, K = self._T_at(image), _K(image, info)
            if T is None:
                T = self._T_cam_S(image)
        roll_rad = horizon_roll_rad(T)
        if roll_rad is not None:
            self._last_roll = roll_rad
        elif T is not None:
            roll_rad = self._last_roll
        arr, T_lvl, M, M_inv = level_frame(arr, T, K, bgr=bgr, roll_rad=roll_rad)
        self._last_M_inv = M_inv
        if M is not None:
            T = T_lvl
            if (
                view is not None
                and screen is not None
                and getattr(screen, "still", None) is not None
            ):
                v_rot = pan.live_view(
                    screen.still,
                    screen.items,
                    screen.selected,
                    self._front,
                    T,
                    K,
                    arr.shape[1],
                    arr.shape[0],
                    self._max_zoom,
                    self._margin,
                )
                view = None if v_rot.why else v_rot
        times["source"], t = _lap(t)
        boxes = self.boxes(image, info, screen, T, K, None if view is None else view.boxes)
        ov = self.overlay(image, info, screen, boxes=boxes)
        ml = self.model_layer(image, info, screen, T, K)
        if ml is not None:
            ov = replace(ov, layers=(ml,) + ov.layers)
        self._sweep = False
        grab = self.grab_layers(image, info, T, K, self._guide)
        if grab and M is not None:
            grab = tuple(rotate_seg_mask(layer, M) for layer in grab)
        if grab:
            banner = any(isinstance(x, gp.StatusPill) for x in grab)
            ov = replace(ov, layers=ov.layers + grab, message="" if banner else ov.message)
            if self._sweep and ov.scanning is None:  # the camera being read: the scan line
                phase = (time.monotonic() % SCAN_PERIOD_S) / SCAN_PERIOD_S
                ov = replace(ov, scanning=phase, scan_text="")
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
        out = self._renderer.render(arr, ov, bgr=bgr, aspect=self._aspect, height=self._height)
        layout = annotate.layout_for(arr.shape, ov, aspect=self._aspect, height=self._height)
        self._shown = (layout, tuple((i.item_id, b) for i, b in boxes))  # for taps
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

    def _decode(self, image):
        """(array, bgr) of a source Image, decoded once however many frames draw it (a still)."""
        src, arr, bgr = self._decoded
        if image is not src:
            arr, bgr = image_array(image)
            self._decoded = (image, arr, bgr)
        return arr, bgr


def _K(image, info) -> np.ndarray:
    """camera_info's K at the image's own size."""
    K = np.asarray(info.k, dtype=float).reshape(3, 3).copy()
    K[0, :] *= image.width / float(info.width or image.width)
    K[1, :] *= image.height / float(info.height or image.height)
    return K


LEVEL_MIN_DEG = 1.0  # skip warpAffine when already horizon-level within 1 deg
LEVEL_MIN_UP_PROJ = 0.15  # hold previous roll when camera points nearly straight up/down


def horizon_roll_rad(T_cam_S, min_proj: float = LEVEL_MIN_UP_PROJ) -> float | None:
    """CCW image rotation (rad) needed so world +Z (arm_mount up) points straight up (-v) in the
    camera image, from T_cam_S (arm_mount -> optical frame). None when T_cam_S is None or the
    camera looks nearly straight up/down (near gimbal lock)."""
    if T_cam_S is None:
        return None
    T = np.asarray(T_cam_S, dtype=float)
    ux, uy = float(T[0, 2]), float(T[1, 2])
    if math.hypot(ux, uy) < min_proj:
        return None
    return math.atan2(ux, -uy)


def level_frame(arr, T_cam_S, K=None, *, bgr: bool = False, roll_rad: float | None = None,
                min_deg: float = LEVEL_MIN_DEG):  # fmt: skip
    """Rotate `arr` around the camera principal point so the horizon is level, filling exposed
    corners with RammpUI's blue backdrop (style.ROLE_BACKDROP), and apply the matching optical-Z
    rotation to `T_cam_S`. Returns (arr, T_rot, M, M_inv); M is None when no rotation is needed."""
    roll = horizon_roll_rad(T_cam_S) if roll_rad is None else float(roll_rad)
    if roll is None or abs(math.degrees(roll)) < min_deg:
        return arr, T_cam_S, None, None
    h, w = arr.shape[:2]
    if K is not None:
        cx, cy = float(K[0, 2]), float(K[1, 2])
    else:
        cx, cy = 0.5 * w, 0.5 * h
    deg = math.degrees(roll)
    M = cv2.getRotationMatrix2D((cx, cy), deg, 1.0)
    M_inv = cv2.getRotationMatrix2D((cx, cy), -deg, 1.0)
    rgb = style.ROLE_BACKDROP
    fill = (
        (int(rgb[2]), int(rgb[1]), int(rgb[0])) if bgr else (int(rgb[0]), int(rgb[1]), int(rgb[2]))
    )
    rot = cv2.warpAffine(
        arr,
        M,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill,
    )
    T_rot = None
    if T_cam_S is not None:
        c, s = math.cos(roll), math.sin(roll)
        R_roll = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        T_rot = np.asarray(T_cam_S, dtype=float).copy()
        T_rot[:3, :] = R_roll @ T_rot[:3, :]
    return rot, T_rot, M, M_inv


def rotate_seg_mask(layer, M):
    """Transform a SegMaskLayer's raw-image polygon contours through affine matrix `M`."""
    if M is None or not isinstance(layer, gp.SegMaskLayer) or not layer.contours:
        return layer
    a, b, tx = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
    c, d, ty = float(M[1, 0]), float(M[1, 1]), float(M[1, 2])
    new_cnts = tuple(
        tuple((a * u + b * v + tx, c * u + d * v + ty) for u, v in poly) for poly in layer.contours
    )
    return replace(layer, contours=new_cnts)


def badged(label: str, badge: str | None) -> str:
    """An item's label with its badge ("can · drive +12 cm"), or the label alone."""
    return f"{label} · {badge}" if badge else label


def pick_box(boxes, xy, radius: float = 0.0):
    """The id of the box under source point `xy` among ((id, (x0, y0, x1, y1)), ...): the
    smallest one containing it (an item in front of a bigger one), else the one whose edge is
    nearest within `radius`, else None (ramms_ui_tools.taps.pick_mask's rule, on boxes)."""
    x, y = float(xy[0]), float(xy[1])
    best, best_key = None, None
    for item_id, b in boxes:
        x0, x1 = sorted((float(b[0]), float(b[2])))
        y0, y1 = sorted((float(b[1]), float(b[3])))
        d = float(np.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)))
        if d > radius:
            continue
        key = (d > 0.0, d, (x1 - x0) * (y1 - y0))  # inside first, then nearest, then smallest
        if best_key is None or key < best_key:
            best, best_key = item_id, key
    return best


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
