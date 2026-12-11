"""One subscription per scene-camera topic for a whole UI press, shared by every view in it.

A press of Close Fridge Door can run the line-up's floor box and close_base's planning view several times (each retry
after a refusal). Each made its own action subscription to the scene image (and the view to its camera info), and
action subscriptions last until the action ends, so a press with retries piled them up. SceneTaps subscribes once per
topic, the first time a view attaches, and hands each message to whoever is attached now."""

from __future__ import annotations

import threading

IMAGE, INFO = "image", "info"


class SceneTaps:
    """`subscribe(kind, topic, callback)`: makes one subscription (the node's create_action_subscription with the
    sensor QoS, from for_engine). `topics`: {IMAGE: the color topic, INFO: its camera_info topic}."""

    def __init__(self, subscribe, topics):
        self._subscribe, self._topics = subscribe, dict(topics)
        self._lock = threading.Lock()
        self._subscribed = set()
        self._listeners = {kind: [] for kind in self._topics}

    @classmethod
    def for_engine(cls, engine, camera) -> SceneTaps:
        """For `camera` (the press's scene WristCamera: topics = (color, info, depth)) on `engine`'s action."""

        def subscribe(kind, topic, callback):
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import CameraInfo, Image

            engine.create_action_subscription(
                Image if kind == IMAGE else CameraInfo, topic, callback, qos_profile_sensor_data
            )

        return cls(subscribe, {IMAGE: camera.topics[0], INFO: camera.topics[1]})

    def attach(self, kind, callback) -> None:
        with self._lock:
            self._listeners[kind].append(callback)
            first = kind not in self._subscribed
            self._subscribed.add(kind)
        if first:
            self._subscribe(kind, self._topics[kind], lambda msg, kind=kind: self._on(kind, msg))

    def detach(self, kind, callback) -> None:
        with self._lock:
            if callback in self._listeners[kind]:
                self._listeners[kind].remove(callback)

    def _on(self, kind, msg) -> None:
        with self._lock:
            listeners = list(self._listeners[kind])
        for callback in listeners:
            callback(msg)
