"""The fridge's front plane, from odom3d's tracked 3D box, published as TF fridge_front_frame.

odom3d (ghcr.io/rammp-org/rammp-perception/odom3d) republishes the scene segmenter's objects on
/perception/object_detections with has_pose: `pose` and `size` are the object's 3D box in the
scene camera's optical frame -- the 8th..92nd percentile extent of its depth points (the fridge's
within 0.6 m of its front surface), axis-aligned in odom, odom being gravity-aligned. Its masks
are not re-projected (mask_id 0, no label_image). It keeps a fridge it has seen while the arm is in
front of it (STATE_OCCLUDED, still with its pose).

From the best `front_class` object (has_pose, score >= front_min_score), in arm.frame (S):

  normal n   level, INTO the fridge: front_normal "robot_forward" (scene_forward_axis of
             base_frame, the fridge faces the robot), "box_face" (the box's level face axis nearest
             to that: exact when the fridge is square to odom) or "from_arm" (from the arm's base
             through the box's centre)
  origin     the box's centre moved back along n to its near extent along n, then front_offset_m
             along n (+ = into the fridge): the plane of the front, at the box's centre height and
             across
  axes       the plane detector's convention (geometry.detector_rotation): z = n, y = world
             down, x = y cross z (right, as seen from the robot)
  width,     the box's extent along x and along up
  height

The extent along n comes from the mask's nearest points, so an open door the segmenter counts as
fridge moves the plane toward the robot: the error is to the safe side (more back-off).

odom3d's front is biased (85-417 mm toward the robot, its centre toward the hinge: see
front_measure.py), so shelf view no longer moves on it: a run measures its own front
(front_measure.FrontMeasure) and uses odom3d's fridge only in that front's report (prior()): not
its 2D box, not its lateral centre (74-195 mm toward the hinge). While a run holds a
front, that front is the one published as TF (hold_for_run).

Node-level, not per action (the plane is wanted between actions and in RViz): its subscription,
TF listener and broadcaster live as long as the node. The callbacks never block.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import rammp_arm
from tf2_ros import TransformException

from . import geometry as geo
from .safe_cb import safe_callback

FRONT_NORMALS = ("robot_forward", "box_face", "from_arm")


def level_unit(v, up) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    v = v - float(v @ up) * up
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        raise ValueError("vertical: no level direction")
    return v / n


def front_normal(mode: str, c_S, R_S_box, forward_S, up) -> np.ndarray:
    """The level normal INTO the fridge, in S."""
    if mode == "from_arm":
        return level_unit(c_S, up)  # the arm's base is S's origin
    fwd = level_unit(forward_S, up)
    if mode == "robot_forward":
        return fwd
    # box_face: the box's level face axes (its two most horizontal axes), the one nearest forward
    axes = []
    for i in range(3):
        a = R_S_box[:, i]
        if abs(float(a @ up)) < 0.5:
            a = level_unit(a, up)
            axes += [a, -a]
    if not axes:
        raise ValueError("the box has no level face")
    return max(axes, key=lambda a: float(a @ fwd))


def front_from_box(c_S, R_S_box, size, n, up, offset=0.0) -> dict:
    """The front plane of the box (centre c_S, axes R_S_box, full size) seen along normal n."""
    c_S, size = np.asarray(c_S, dtype=float), np.asarray(size, dtype=float)
    half = np.abs(R_S_box.T @ n) @ (size / 2.0)  # the box's half extent along n
    origin = c_S - (half - offset) * n
    R = geo.detector_rotation(n, up)
    return dict(
        origin=origin,
        R=R,
        normal=n.copy(),
        width=float(np.abs(R_S_box.T @ R[:, 0]) @ size),
        height=float(np.abs(R_S_box.T @ up) @ size),
        depth=float(2.0 * half),
    )


def average_fronts(fronts) -> dict:
    """One front from several estimates of it (front_from_box dicts): the mean origin, normal (made
    level again), width, height and depth, its axes rebuilt. Shelf view holds this for a run."""
    up = -np.asarray(fronts[0]["R"], dtype=float)[:, 1]
    n = level_unit(np.sum([np.asarray(f["normal"], dtype=float) for f in fronts], axis=0), up)
    return dict(
        origin=np.mean([np.asarray(f["origin"], dtype=float) for f in fronts], axis=0),
        R=geo.detector_rotation(n, up),
        normal=n,
        width=float(np.mean([f["width"] for f in fronts])),
        height=float(np.mean([f["height"] for f in fronts])),
        depth=float(np.mean([f["depth"] for f in fronts])),
    )


STATE_VISIBLE = 0  # rammp_perception_interfaces/DetectedObject.STATE_VISIBLE


def candidates(msg, cls: str, min_score: float):
    """Every `cls` object with a 3D box and score >= min_score."""
    return [
        o
        for o in msg.objects
        if o.perception_class == cls
        and o.has_pose
        and o.score >= min_score
        and min(o.size.x, o.size.y, o.size.z) > 0.0
    ]


def select(msg, cls: str, min_score: float):
    """The `cls` object with a 3D box to use, or None: a visible one before an occluded one
    (odom3d keeps publishing a track that is in view but blocked, with its old box), then the
    highest score. The track's id (`fridge_<n>`) plays no part."""
    objs = candidates(msg, cls, min_score)
    if not objs:
        return None
    return max(objs, key=lambda o: (o.state == STATE_VISIBLE, o.score))


class FrontTracker:
    """Keeps the latest fridge front (in arm.frame) and publishes it as TF while active.

    When given an action-scoped `tf_buffer` (the normal live path), every ROS entity lives inside
    the action's ActionScope (`create_action_subscription`, `create_action_publisher`) so zero
    `/tf` or detection callbacks run when the capability is idle."""

    def __init__(self, node, cfg, tf_buffer=None):
        from rammp_perception_interfaces.msg import ObjectDetections
        from rclpy.qos import qos_profile_sensor_data

        self._node, self._log = node, node.get_logger()
        self.topic = cfg["front_detections_topic"]
        self.cls = cfg["front_class"]
        self.min_score = float(cfg["front_min_score"])
        self.mode = cfg["front_normal"]
        self.offset = float(cfg["front_offset_m"])
        self.lateral = float(cfg.get("front_lateral_offset_m", 0.0))  # + = robot's left
        self.fixed = bool(cfg.get("front_fixed", False))
        self.fixed_origin = np.asarray(cfg.get("front_fixed_origin_m", [0.0] * 3), dtype=float)
        self.fixed_size = [float(v) for v in cfg.get("front_fixed_size_m", [0.0, 0.0])]
        self.frame = cfg["front_frame"]
        self.max_age_s = float(cfg["front_max_age_s"])
        self.base_frame, self.up_frame = cfg["base_frame"], cfg["up_frame"]
        self._up_U = geo.axis_vector(cfg["up_axis"])
        self._fwd_B = geo.axis_vector(cfg["scene_forward_axis"])
        self._lock = threading.Lock()
        self._latest = None  # (front dict, monotonic time, instance_id, 2D box or None)
        self._held = None  # a run's measured front: published instead of odom3d's
        self._chosen_id = None  # the track the last estimate came from
        self._warned = set()
        self._pub_stop = threading.Event()
        self._pub_thread = None
        self._tf_pub = None
        self._tfb = None
        if tf_buffer is not None:
            self._buffer = tf_buffer
            self._listener = None
            node.create_action_subscription(
                ObjectDetections,
                self.topic,
                safe_callback(self._on_dets, self._log, "front.dets"),
                qos_profile_sensor_data,
            )
            try:
                from tf2_msgs.msg import TFMessage

                self._tf_msg_cls = TFMessage
                self._tf_pub = node.create_action_publisher(TFMessage, "/tf", 10)
            except ImportError:
                from tf2_ros import TransformBroadcaster

                self._tf_msg_cls = None
                self._tfb = TransformBroadcaster(node)
            period = 1.0 / max(0.5, float(cfg["front_tf_hz"]))
            self._pub_thread = threading.Thread(
                target=self._publish_loop, args=(period,), daemon=True, name="front_tf_pub"
            )
            self._pub_thread.start()
        else:
            from rclpy.callback_groups import ReentrantCallbackGroup
            from tf2_ros import Buffer, TransformBroadcaster, TransformListener

            self._buffer = Buffer()
            self._listener = TransformListener(self._buffer, node, spin_thread=False)
            self._tfb = TransformBroadcaster(node)
            self._tf_msg_cls = None
            group = ReentrantCallbackGroup()
            node.create_subscription(
                ObjectDetections,
                self.topic,
                safe_callback(self._on_dets, self._log, "front.dets"),
                qos_profile_sensor_data,
                callback_group=group,
            )
            node.create_timer(
                1.0 / float(cfg["front_tf_hz"]),
                safe_callback(self._publish, self._log, "front.publish"),
                callback_group=group,
            )

    def close(self) -> None:
        """Stop the action-scoped TF publish thread before ActionScope tears down its publisher."""
        self._pub_stop.set()
        t = self._pub_thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)
        self._pub_thread = None

    def _publish_loop(self, period: float) -> None:
        while not self._pub_stop.wait(period):
            try:
                self._publish()
            except Exception as exc:  # noqa: BLE001 -- best-effort RViz TF frame
                self._warn_once("pub", f"fridge front: TF publish failed: {exc!r}")

    # ---------------------------------------------------------------- input

    def _lookup(self, target: str, source: str) -> np.ndarray:
        from rclpy.time import Time

        if target.lstrip("/") == source.lstrip("/"):
            return np.eye(4)
        t = self._buffer.lookup_transform(target, source, Time()).transform
        return geo.transform_from_pq(
            (t.translation.x, t.translation.y, t.translation.z),
            (t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w),
        )

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            self._log.warning(message)

    def _on_dets(self, msg) -> None:
        obj = select(msg, self.cls, self.min_score)
        if obj is None:
            return
        switched = obj.instance_id != self._chosen_id
        if switched and self._chosen_id is not None:
            others = ", ".join(
                f"{o.instance_id} ({'visible' if o.state == STATE_VISIBLE else 'occluded'}, "
                f"{o.score:.2f}, {o.size.x:.2f} x {o.size.y:.2f} x {o.size.z:.2f} m)"
                for o in candidates(msg, self.cls, self.min_score)
            )
            self._log.info(
                f"fridge front: now from {obj.instance_id} (was {self._chosen_id}); "
                f"candidates: {others}"
            )
        S = rammp_arm.FRAME
        try:
            T_SC = self._lookup(S, msg.header.frame_id)
            up = self._lookup(S, self.up_frame)[:3, :3] @ self._up_U
            fwd = self._lookup(S, self.base_frame)[:3, :3] @ self._fwd_B
        except TransformException as exc:
            self._warn_once("tf", f"fridge front: no TF to {S} ({exc}); not tracking it")
            return
        p, q = obj.pose.position, obj.pose.orientation
        T_CB = geo.transform_from_pq((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
        T_SB = T_SC @ T_CB
        size = np.array([obj.size.x, obj.size.y, obj.size.z])
        try:
            n = front_normal(self.mode, T_SB[:3, 3], T_SB[:3, :3], fwd, up)
            front = front_from_box(T_SB[:3, 3], T_SB[:3, :3], size, n, up, self.offset)
        except ValueError as exc:
            self._warn_once("geom", f"fridge front: {exc}")
            return
        self._correct(front)
        if float(n @ (front["origin"])) <= 0.0:
            self._warn_once("behind", "fridge front: the fridge is not ahead of the arm; ignored")
            return
        box = tuple(float(v) for v in obj.box) if len(obj.box) == 4 else None
        if box is not None and (obj.state != STATE_VISIBLE or box[2] <= box[0] or box[3] <= box[1]):
            box = None  # occluded: its box is old
        with self._lock:
            self._latest = (front, time.monotonic(), obj.instance_id, box)
        self._chosen_id = obj.instance_id
        if switched:
            o = front["origin"]
            self._log.info(
                f"fridge front ({obj.instance_id}): ({o[0]:.3f}, {o[1]:.3f}, {o[2]:.3f}) in {S}, "
                f"{front['width']:.2f} x {front['height']:.2f} m, normal "
                f"({n[0]:+.2f}, {n[1]:+.2f}, {n[2]:+.2f}) ({self.mode}); TF {self.frame}"
            )

    def _correct(self, front) -> None:
        """Hot-patch 12-08: front_fixed (measured origin and size) or front_lateral_offset_m."""
        if self.fixed:
            front["origin"] = self.fixed_origin.copy()
            if self.fixed_size[0] > 0.0:
                front["width"] = self.fixed_size[0]
            if self.fixed_size[1] > 0.0:
                front["height"] = self.fixed_size[1]
            return
        # the plane's x axis is the robot's right (geometry.detector_rotation): left is -x
        front["origin"] = front["origin"] - self.lateral * front["R"][:, 0]

    # ---------------------------------------------------------------- output

    def latest(self, max_age_s=None):
        """(front dict, age s, instance_id) if one is at most max_age_s (front_max_age_s) old."""
        limit = self.max_age_s if max_age_s is None else max_age_s
        with self._lock:
            got = self._latest
        if got is None:
            return None
        front, t, iid, _ = got
        age = time.monotonic() - t
        return (front, age, iid) if age <= limit else None

    def prior(self):
        """front_measure.Odom3dPrior of the latest estimate at most front_max_age_s old (front and
        box None when there is none)."""
        from .front_measure import Odom3dPrior

        with self._lock:
            got = self._latest
        if got is None or time.monotonic() - got[1] > self.max_age_s:
            return Odom3dPrior(None, None, "")
        return Odom3dPrior(got[0], got[3], got[2])

    def hold_for_run(self, front) -> None:
        """Publish `front` as TF instead of odom3d's while a run holds it (None: odom3d's again)."""
        with self._lock:
            self._held = front

    def hold(self, ctx, frames: int, wait_s: float):
        """The front averaged over up to `frames` estimates (each a new one, at most
        front_max_age_s old) seen within wait_s, honouring pause and cancel: (front, how many,
        instance_id), or None. Shelf view holds it for the whole run (the arm in front of the
        fridge hides it from the scene camera)."""
        deadline = time.monotonic() + wait_s
        got, seen = [], None
        while len(got) < frames and time.monotonic() <= deadline:
            with self._lock:
                latest = self._latest
            if (
                latest is not None
                and latest[1] != seen
                and (time.monotonic() - latest[1] <= self.max_age_s)
            ):
                seen = latest[1]
                got.append(latest)
            ctx.checkpoint()
            time.sleep(0.05)
        if not got:
            return None
        return average_fronts([g[0] for g in got]), len(got), got[-1][2]

    def wait(self, ctx, wait_s: float):
        """latest(), polled for up to wait_s (honouring pause and cancel)."""
        deadline = time.monotonic() + wait_s
        while True:
            got = self.latest()
            if got is not None or time.monotonic() > deadline:
                return got
            ctx.checkpoint()
            time.sleep(0.05)

    def _publish(self) -> None:
        from geometry_msgs.msg import TransformStamped

        with self._lock:
            held = self._held
        got = self.latest() if held is None else (held,)
        if got is None:
            return
        front = got[0]
        t = TransformStamped()
        t.header.stamp = self._node.get_clock().now().to_msg()
        t.header.frame_id = rammp_arm.FRAME
        t.child_frame_id = self.frame
        o, qv = front["origin"], geo.matrix_to_quat(front["R"])
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (
            float(v) for v in o
        )
        r = t.transform.rotation
        r.x, r.y, r.z, r.w = (float(v) for v in qv)
        if self._tf_pub is not None and self._tf_msg_cls is not None:
            if not self._pub_stop.is_set():
                try:
                    self._tf_pub.publish(self._tf_msg_cls(transforms=[t]))
                except Exception:  # noqa: BLE001 -- publisher torn down concurrently on close()
                    pass
        elif self._tfb is not None:
            self._tfb.sendTransform(t)
