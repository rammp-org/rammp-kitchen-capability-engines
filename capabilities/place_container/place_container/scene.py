"""The scene camera's latest frame for place_here's tap-to-place: depth (aligned to colour), camera_info, the scene
segmenter's detections and tf, all for the running action only (create_action_subscription /
create_action_tf_buffer: the engine destroys them when the action ends). Read-only: nothing here moves anything.

`grab()` returns a spots.Scene in the arm's frame. With the segmenter's detections it waits for a frame that has the
table's mask and uses the depth frame that mask was computed on (same stamp): the segmenter answers ~0.2 s after
the image, so the newest depth would not be the mask's, and a fresh subscription has depth before any mask. The
conversions (`depth_metres`, `label_array`, `matrix`), `paired` and `masks` are plain functions, tested without ROS.

The table's masks come from one of three places (`grab`'s `clear` and `sam3`): odom3d's `/perception/table_clear`
(per table it tracks, the clear part of its top and the rest of it, with the stamp of the frame they were computed
on; published only while subscribed), the scene segmenter's own `table` mask, or SAM3 on request.
"""

import collections
import threading
import time

import numpy as np

from . import spots, table_view

DEPTH_KEEP = 30  # depth frames kept (~2 s at 15 Hz) to find the one a mask was computed on
PAIR_TOL_S = 0.005  # a mask and its depth frame: the same image stamp (the segmenter copies the image's header)
DEPTH_SCALE = {"16UC1": 0.001, "mono16": 0.001, "32FC1": 1.0}  # encoding -> metres per unit
# a source's perception classes -> the Scene's classes for the table (the other classes stay as they are)
SEGMENTER_CLASSES = {spots.TABLE_CLASS: spots.TABLE_CLASS}
# odom3d's table_clear (rammp-perception docs/interface.md): `table clear` is the clear part of a table's top,
# `table` the rest of the top (within 2 cm of something on it)
CLEAR_CLASSES = {"table clear": spots.TABLE_CLASS, "table": spots.TAKEN_CLASS}


def depth_metres(msg):
    """A sensor_msgs/Image of depth -> HxW float32 metres (0 = none)."""
    scale = DEPTH_SCALE.get(msg.encoding)
    if scale is None:
        raise ValueError(f"depth encoding {msg.encoding!r} (expected one of {sorted(DEPTH_SCALE)})")
    dtype = np.dtype(np.uint16 if scale != 1.0 else np.float32).newbyteorder(">" if msg.is_bigendian else "<")
    row = msg.step // dtype.itemsize
    depth = np.frombuffer(bytes(msg.data), dtype=dtype).reshape(msg.height, row)[:, : msg.width]
    out = depth.astype(np.float32) * scale
    out[~np.isfinite(out)] = 0.0
    return out


def label_array(msg):
    """ObjectDetections.label_image (mono16) -> HxW uint16, or None when it is empty."""
    if msg.width == 0 or msg.height == 0:
        return None
    dtype = np.dtype(np.uint16).newbyteorder(">" if msg.is_bigendian else "<")
    row = msg.step // 2
    return np.frombuffer(bytes(msg.data), dtype=dtype).reshape(msg.height, row)[:, : msg.width].astype(np.uint16)


def matrix(transform):
    """geometry_msgs/Transform -> 4x4."""
    q, t = transform.rotation, transform.translation
    x, y, z, w = np.array([q.x, q.y, q.z, q.w]) / np.linalg.norm([q.x, q.y, q.z, q.w])
    T = np.eye(4)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    T[:3, 3] = [t.x, t.y, t.z]
    return T


def stamp_s(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def paired(depths, dets, classes=SEGMENTER_CLASSES):
    """The depth frame in `depths` that `dets` (ObjectDetections) was computed on, if `dets` has a mask of the table
    (one of `classes`); else None."""
    if dets is None or not any(
        o.perception_class in classes and o.mask_id and o.state == o.STATE_VISIBLE for o in dets.objects
    ):
        return None
    t = stamp_s(dets.header)
    return next((d for d in reversed(depths) if abs(stamp_s(d.header) - t) <= PAIR_TOL_S), None)


def masks(dets, classes):
    """spots.Scene's `objects` of `dets`: [(class, mask_id)] of its visible objects, the table's named by `classes`."""
    return [
        (classes.get(o.perception_class, o.perception_class), int(o.mask_id))
        for o in dets.objects
        if o.state == o.STATE_VISIBLE
    ]


class NoTableMask(RuntimeError):
    """The segmenter's detections came, but none with the table's mask in time."""


class Sam3:
    """SAM3's masks of the table on request (rammp_perception_interfaces/srv/Detect, `prompt` on the scene
    camera's colour): the fallback for when the scene segmenter's table mask is missing or bad. Its answer
    has the same stamp as the colour (and depth) frame it segmented. The client is the running action's."""

    def __init__(self, node, service, prompt, score_min, image_topic):
        from rammp_perception_interfaces.srv import Detect

        self.service, self.prompt = service, prompt
        self._request = Detect.Request(prompts=[prompt], image_topic=image_topic, score_threshold=score_min)
        self._client = node._action_scope().create_client(Detect, service)

    def detect(self, deadline):
        """ObjectDetections of `prompt` on the newest colour frame, or None (no answer before `deadline`)."""
        if not self._client.wait_for_service(timeout_sec=max(0.0, deadline - time.monotonic())):
            raise RuntimeError(f"SAM3 ({self.service}) isn't running")
        future = self._client.call_async(self._request)
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not future.done():
            self._client.remove_pending_request(future)
            return None
        response = future.result()
        return response.detections if response.success else None


class SceneCamera:
    """Subscribes for the running action: make it inside execute()."""

    def __init__(self, node, base_frame, depth_topic, info_topic, detections_topic="", color_topic="", clear_topic=""):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image

        self.node, self.base_frame = node, base_frame
        self.topics = (depth_topic, info_topic, detections_topic)
        self.color_topic, self.clear_topic = color_topic, clear_topic
        self._lock = threading.Lock()
        self._depths = collections.deque(maxlen=DEPTH_KEEP)
        self._colors = collections.deque(maxlen=DEPTH_KEEP) if color_topic else None
        self._info = self._detections = self._clear = None
        self.tf = node.create_action_tf_buffer()
        qos = qos_profile_sensor_data
        node.create_action_subscription(Image, depth_topic, self._add_depth, qos)
        node.create_action_subscription(CameraInfo, info_topic, self._set("_info"), qos)
        if color_topic:  # the picker's picture: the colour frame of the same stamp as the depth
            node.create_action_subscription(Image, color_topic, self._add_color, qos)
        self.detections = False
        if detections_topic or clear_topic:
            try:
                from rammp_perception_interfaces.msg import ObjectDetections
            except ImportError:  # the image without the perception interfaces: the depth plane only
                node.get_logger().warning("rammp_perception_interfaces missing: no table masks, the depth plane only")
            else:
                if detections_topic:
                    node.create_action_subscription(ObjectDetections, detections_topic, self._set("_detections"), qos)
                    self.detections = True
                if clear_topic:  # odom3d works it out only while this subscription is there
                    node.create_action_subscription(ObjectDetections, clear_topic, self._set("_clear"), qos)

    def object_points(self, perception_class, min_score=0.5, max_points=2000):
        """(N, 2) x, y (m, base frame) of the newest segmenter frame's visible `perception_class` masks scored at
        least `min_score` (the raw segmenter also gives low-score masks of that class on other things), on the depth
        frame they were computed on; None when there is none (not detected, no depth of that stamp, no tf)."""
        got = self._class_points(perception_class, min_score)
        if got is None:
            return None
        pts = got[0]
        return pts[:: max(1, len(pts) // max_points), :2]

    def object_centres(self, perception_class, min_score=0.5, min_points=30):
        """[(x, y, score)] (m, base frame): each visible `perception_class` mask of the newest segmenter frame scored
        at least `min_score`, at the median of its depth points (the faces the camera sees); [] when there is none."""
        got = self._class_points(perception_class, min_score)
        if got is None:
            return []
        pts, labels, scores = got
        out = []
        for mask_id, score in scores.items():
            mine = pts[labels == mask_id]
            if len(mine) >= min_points:
                x, y = np.median(mine[:, :2], axis=0)
                out.append((float(x), float(y), float(score)))
        return out

    def _class_points(self, perception_class, min_score):
        """(points (N, 3) base frame, each point's mask id, {mask id: score}) of the newest segmenter frame's visible
        `perception_class` masks scored at least `min_score`; None when there is none."""
        from rclpy.time import Time

        with self._lock:
            dets, depths, info = self._detections, list(self._depths), self._info
        if dets is None or info is None:
            return None
        scores = {
            int(o.mask_id): float(o.score)
            for o in dets.objects
            if o.perception_class == perception_class
            and o.score >= min_score
            and o.mask_id
            and o.state == o.STATE_VISIBLE
        }
        t = stamp_s(dets.header)
        depth = next((d for d in reversed(depths) if abs(stamp_s(d.header) - t) <= PAIR_TOL_S), None)
        if not scores or depth is None:
            return None
        frame = depth.header.frame_id.lstrip("/") or info.header.frame_id.lstrip("/")
        try:
            T = matrix(self.tf.lookup_transform(self.base_frame, frame, Time()).transform)
        except Exception:  # tf2's own exceptions
            return None
        pts, idx = spots.cloud(depth_metres(depth), np.asarray(info.k).reshape(3, 3), T)
        labels = label_array(dets.label_image).ravel()[idx]
        keep = np.isin(labels, list(scores))
        if not keep.any():
            return None
        return pts[keep], labels[keep], scores

    def _add_depth(self, msg):
        with self._lock:
            self._depths.append(msg)

    def _add_color(self, msg):
        with self._lock:
            self._colors.append(msg)

    def _set(self, name):
        def store(msg):
            with self._lock:
                setattr(self, name, msg)

        return store

    def grab(self, timeout_s, checkpoint=lambda: None, newer_than=None, sam3=None, clear=False):
        """The newest frame as a spots.Scene, waiting up to `timeout_s` for depth, camera_info, tf and (with the
        segmenter's detections) a frame with the table's mask, (with a colour topic) its colour frame as
        `scene.rgb`, and (`newer_than`, a stamp in s) a frame after that one. With `sam3` (a Sam3) the table's
        mask is SAM3's, asked for each try, instead of the segmenter's; with `clear` it is odom3d's table_clear
        (the clear part of the top as the table, the rest of it as spots.TAKEN_CLASS). Raises RuntimeError (why)
        when something is missing: NoTableMask when only the mask is."""
        from rclpy.time import Time

        deadline = time.monotonic() + timeout_s
        why, no_mask = "", False
        while True:
            checkpoint()
            if sam3 is not None:  # ~0.65 s a call: SAM3 segments the newest colour frame
                with self._lock:
                    have_depth = bool(self._depths)
                dets = sam3.detect(deadline) if have_depth else None
            with self._lock:
                depths, info = list(self._depths), self._info
                dets = self._clear if clear else self._detections if sam3 is None else dets
                colors = list(self._colors) if self._colors is not None else None
            classes = (
                CLEAR_CLASSES if clear else SEGMENTER_CLASSES if sam3 is None else {sam3.prompt: spots.TABLE_CLASS}
            )
            masked = clear or self.detections or sam3 is not None
            depth = (paired(depths, dets, classes) if masked else depths[-1]) if depths else None
            no_mask = bool(depths) and info is not None and depth is None
            color = None
            if depth is not None and colors is not None:
                t = stamp_s(depth.header)
                color = next((c for c in reversed(colors) if abs(stamp_s(c.header) - t) <= PAIR_TOL_S), None)
            if newer_than is not None and depth is not None and stamp_s(depth.header) <= newer_than + PAIR_TOL_S:
                why = "no new frame from the scene camera since the last one"
            elif colors is not None and depth is not None and color is None:
                why = f"no colour frame with the depth frame's stamp ({self.color_topic})"
            elif no_mask:
                why = (
                    f"the segmenter didn't see the table in {timeout_s:.0f} s ({self.topics[2]}: "
                    + ("no detections" if dets is None else "no table mask")
                    + ")"
                    if sam3 is None
                    else f"SAM3 didn't see the table in {timeout_s:.0f} s (prompt {sam3.prompt!r})"
                )
                if clear:
                    why = (
                        f"odom3d didn't see the table in {timeout_s:.0f} s ({self.clear_topic}: "
                        + ("no message" if dets is None else "no table's top in view")
                        + ")"
                    )
            elif depth is None or info is None:
                why = f"no depth or camera_info from the scene camera ({self.topics[0]}, {self.topics[1]})"
            else:
                frame = depth.header.frame_id.lstrip("/") or info.header.frame_id.lstrip("/")
                try:
                    tf = self.tf.lookup_transform(self.base_frame, frame, Time())
                except Exception as e:  # tf2's own exceptions: not there yet
                    why = f"no tf {self.base_frame} <- {frame} ({type(e).__name__})"
                else:
                    break
            if time.monotonic() > deadline:
                raise (NoTableMask if no_mask else RuntimeError)(why)
            time.sleep(0.05)
        d = depth_metres(depth)
        if (info.width, info.height) != (d.shape[1], d.shape[0]):
            raise RuntimeError(
                f"the depth image is {d.shape[1]}x{d.shape[0]} but camera_info {info.width}x{info.height}: "
                "depth must be aligned to colour"
            )
        labels, objects = None, ()
        if masked:  # paired with this depth frame above; SAM3's prompt is the table
            labels = label_array(dets.label_image)
            objects = masks(dets, classes)
        scene = spots.Scene(
            d, np.asarray(info.k).reshape(3, 3), matrix(tf.transform), labels, objects, stamp_s(depth.header), "camera"
        )
        scene.rgb = table_view.rgb_array(color) if color is not None else None
        return scene
