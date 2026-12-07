"""The wrist camera on the touchscreen while the user looks around, with what SAM 3 tracks boxed.

WristFeed.start() opens the UI's camera feed (ctx.set_overlay_visible) and, from its own thread,
publishes the newest wrist colour frame to it (ctx.publish_overlay_image) at ui_overlay_hz, so
the servo loop never waits on an image. With a TrackingSession, every visible food / drink SAM 3
tracks is boxed and named on the frame. stop() ends the thread, the tracking and the feed.

Its two subscriptions are the action's (create_action_subscription) and are only made by start():
every image costs the executor time, so there are none while the arm is planned to the fridge.
Read-only: nothing here commands the arm.
"""

from __future__ import annotations

import threading

from .sam3_tracking import DETECTIONS_TOPIC, STATE_VISIBLE

FRESH_NS = 500_000_000  # boxes older than this against the frame are not drawn (the camera moved)
BOX_BGR, TEXT_BGR = (0, 200, 255), (0, 255, 255)


def stamp_ns(msg) -> int:
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def boxes_for(image, dets, prompts) -> list:
    """(text, [x0, y0, x1, y1]) for each visible object of ours in `dets`, if it is as new as
    `image` to within FRESH_NS."""
    if dets is None or abs(stamp_ns(image) - stamp_ns(dets)) > FRESH_NS:
        return []
    return [
        (f"{o.instance_id} {o.score:.2f}", [int(round(float(v))) for v in o.box[:4]])
        for o in dets.objects
        if o.perception_class in prompts and o.state == STATE_VISIBLE
    ]


class WristFeed:
    """One action's camera feed. Make it inside execute(); start() once, stop() in a finally."""

    def __init__(self, engine, ctx, cfg, tracking=None):
        self._engine = engine
        self._ctx = ctx
        self._log = engine.get_logger()
        self._tracking = tracking  # sam3_tracking.TrackingSession, or None: the bare feed
        self._topic = cfg["wrist_color_topic"]
        self._hz = float(cfg["ui_overlay_hz"])
        self._lock = threading.Lock()
        self._image = self._dets = None
        self._bridge = None
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> None:
        if self._hz <= 0 or self._thread is not None:
            return
        from rclpy.qos import QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import Image

        sub = self._engine.create_action_subscription
        sub(Image, self._topic, self._on_image, qos_profile_sensor_data)
        if self._tracking is not None:
            from rammp_perception_interfaces.msg import ObjectDetections

            sub(ObjectDetections, DETECTIONS_TOPIC, self._on_dets, QoSProfile(depth=2))
            self._tracking.want()
        self._ctx.set_overlay_visible(True)
        self._thread = threading.Thread(target=self._run, name="wrist_feed", daemon=True)
        self._thread.start()
        self._log.info(f"wrist feed on the UI: {self._topic} at {self._hz:g} Hz")

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._thread = None
        if self._tracking is not None:
            self._tracking.release()
        self._ctx.set_overlay_visible(False)

    def _on_image(self, msg) -> None:  # on the executor: must never block
        with self._lock:
            self._image = msg

    def _on_dets(self, msg) -> None:
        with self._lock:
            self._dets = msg

    def _run(self) -> None:
        sent = None
        while not self._stop.wait(1.0 / self._hz):
            with self._lock:
                image, dets = self._image, self._dets
            if image is None or image is sent:
                continue
            sent = image
            try:
                self._ctx.publish_overlay_image(self._boxed(image, dets))
            except Exception as exc:  # noqa: BLE001 -- a picture only: never the action's problem
                self._log.warning(f"wrist feed: {exc!r}", throttle_duration_sec=10.0)

    def _boxed(self, image, dets):
        """`image` with the tracked objects drawn on it; `image` itself when there are none."""
        items = boxes_for(image, dets, self._tracking.prompts) if self._tracking else []
        if not items:
            return image
        import cv2
        from cv_bridge import CvBridge

        if self._bridge is None:
            self._bridge = CvBridge()
        img = self._bridge.imgmsg_to_cv2(image).copy()  # in the camera's own encoding
        bgr = image.encoding.startswith("bgr")
        box, text = (BOX_BGR, TEXT_BGR) if bgr else (BOX_BGR[::-1], TEXT_BGR[::-1])
        for label, (x0, y0, x1, y1) in items:
            cv2.rectangle(img, (x0, y0), (x1, y1), box, 2)
            cv2.putText(
                img, label, (x0 + 2, max(14, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text, 1,
                cv2.LINE_AA,
            )
        out = self._bridge.cv2_to_imgmsg(img, encoding=image.encoding)
        out.header = image.header
        return out
