"""A run's rosbag: enough to see again what the run saw, kept small (the fridge's bag.py, feature/15-fridge).

Each camera's colour, depth and intrinsics (the wrist camera's, and the scene camera's when it has topics) as matched
sets, `frame_hz` of them a second (the cameras run at 15); the extra topics (boxer's 3D boxes) at `frame_hz` too; all of
/tf_static, and /tf at TF_HZ for each set of frames it carries (with /tf_static: where each camera was for each frame).
Optionally a camera's rectified stereo pair (`stereo`): both images and both camera_infos as one matched set, at
`frame_hz` too, so a learned stereo matcher (FoundationStereo) can be run later on the same views as the camera's own
depth. The camera_infos carry the rectified projections: the baseline, and which image is the left one (the right
camera's P[0][3] = -fx * baseline). Don't assume it from the topic names: the OAK driver names its left mono infra2.
The run's own record (`state`, as button_press's bag): the arm's /joint_states, /ee_state and /gripper_state at
ARM_HZ, /control_status as it changes, and /rosout: this node's lines from INFO (the run's progress, what console.log
holds with debug files on) and every other node's from WARN (the driver's and the planner's refusals). Raw, lossless,
sqlite3. `max_mb`: once the bag holds this much, no more camera frames, stereo pairs or extra topics go in (TF and the
run's record still do, a few KB a second), so a long or stuck run can't fill the disk.
"""

import threading

import message_filters
import rosbag2_py
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage

SYNC_SLOP_S = 0.05  # colour, depth and camera_info within this of each other are one frame (perception.WristCamera's)
STEREO_SLOP_S = 0.01  # a stereo pair's two images and infos: one exposure, one stamp (frames are 67 ms apart at 15 Hz)
TF_HZ = 5.0
ARM_HZ = 10.0
ROSOUT_OWN_MIN_LEVEL = 20  # rcl_interfaces/Log: 20 INFO, 30 WARN, 40 ERROR, 50 FATAL -- this node's lines
ROSOUT_MIN_LEVEL = 30  # ... and every other node's
EVERY = 0.0  # a state topic's hz: every message
TF_QOS = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
TF_STATIC_QOS = QoSProfile(
    depth=100, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL
)


def state_topics():
    """The run's own record for RunBag(state=): [(topic, type name, message class, hz, qos)]."""
    from rammp_arm_interfaces.msg import EeState, GripperState
    from rammp_common_interfaces.msg import ControlStatus
    from rcl_interfaces.msg import Log
    from sensor_msgs.msg import JointState

    return [
        ("/joint_states", "sensor_msgs/msg/JointState", JointState, ARM_HZ, qos_profile_sensor_data),
        ("/ee_state", "rammp_arm_interfaces/msg/EeState", EeState, ARM_HZ, qos_profile_sensor_data),
        ("/gripper_state", "rammp_arm_interfaces/msg/GripperState", GripperState, ARM_HZ, qos_profile_sensor_data),
        ("/control_status", "rammp_common_interfaces/msg/ControlStatus", ControlStatus, EVERY, TF_STATIC_QOS),
        ("/rosout", "rcl_interfaces/msg/Log", Log, EVERY, 100),
    ]


class _Input(message_filters.SimpleFilter):
    """A message_filters input on the running action's subscription (message_filters.Subscriber makes a plain one)."""

    def __init__(self, node, msg_type, topic, qos):
        super().__init__()
        node.create_action_subscription(msg_type, topic, self.signalMessage, qos)


class RunBag:
    """Records into `run_dir`/bag from now until `close()`. Make it inside the action (its subscriptions are the
    action's, as create_action_subscription's)."""

    def __init__(self, node, run_dir, cameras, frame_hz, extra=(), stereo=(), max_mb=None, state=()):
        """`cameras`: [(colour, camera_info, depth topic)], the first the wrist camera's (close() counts its frames).
        `extra`: [(topic, type name, message class)] thinned to `frame_hz` (no publisher: nothing recorded).
        `stereo`: [(image, camera_info, other image, other camera_info)], each a rectified pair recorded as one set at
        `frame_hz` (stereo_pairs counts them; no publisher: nothing recorded).
        `state`: [(topic, type name, message class, hz, qos)] (state_topics()), at `hz` each (EVERY: all), past
        max_mb too; /rosout keeps this node's lines from ROSOUT_OWN_MIN_LEVEL, the others' from ROSOUT_MIN_LEVEL."""
        self._own = node.get_name()
        self._state_period_ns = {topic: int(1e9 / hz) if hz else 0 for topic, _, _, hz, _ in state}
        self.node, self.period_ns = node, int(1e9 / frame_hz)
        self.max_bytes = None if max_mb is None else int(max_mb * 1e6)
        self.bytes, self.full = 0, False  # written so far; whether max_mb stopped the frames
        self.tf_period_ns = int(1e9 / TF_HZ)
        self._lock = threading.Lock()
        self._last_frame, self._last_tf = {}, {}
        self._counts = {cam: 0 for cam in cameras}
        self._stereo_counts = {pair: 0 for pair in stereo}
        self._wrist = cameras[0]
        self._writer = rosbag2_py.SequentialWriter()
        self._writer.open(
            rosbag2_py.StorageOptions(uri=str(run_dir / "bag"), storage_id="sqlite3"),
            rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
        )
        self.topics = {"/tf": "tf2_msgs/msg/TFMessage", "/tf_static": "tf2_msgs/msg/TFMessage"}
        for color_topic, info_topic, depth_topic in cameras:
            self.topics.update(
                {
                    color_topic: "sensor_msgs/msg/Image",
                    info_topic: "sensor_msgs/msg/CameraInfo",
                    depth_topic: "sensor_msgs/msg/Image",
                }
            )
        for pair in stereo:
            self.topics.update(
                dict(zip(pair, ("sensor_msgs/msg/Image", "sensor_msgs/msg/CameraInfo") * 2, strict=True))
            )
        self.topics.update({topic: type_name for topic, type_name, _ in extra})
        self.topics.update({topic: type_name for topic, type_name, _, _, _ in state})
        for name, msg_type in self.topics.items():
            self._writer.create_topic(rosbag2_py.TopicMetadata(name=name, type=msg_type, serialization_format="cdr"))
        self._syncs = []
        for cam in cameras:
            inputs = [
                _Input(node, Image, cam[0], qos_profile_sensor_data),
                _Input(node, CameraInfo, cam[1], qos_profile_sensor_data),
                _Input(node, Image, cam[2], qos_profile_sensor_data),
            ]
            sync = message_filters.ApproximateTimeSynchronizer(inputs, 10, SYNC_SLOP_S)
            sync.registerCallback(lambda c, i, d, cam=cam: self._on_frame(cam, c, i, d))
            self._syncs.append(sync)
        for pair in stereo:
            inputs = [
                _Input(node, msg_type, topic, qos_profile_sensor_data)
                for topic, msg_type in zip(pair, (Image, CameraInfo, Image, CameraInfo), strict=True)
            ]
            sync = message_filters.ApproximateTimeSynchronizer(inputs, 10, STEREO_SLOP_S)
            sync.registerCallback(lambda *msgs, pair=pair: self._on_stereo(pair, msgs))
            self._syncs.append(sync)
        for topic, _, msg_class in extra:
            node.create_action_subscription(msg_class, topic, lambda m, topic=topic: self._on_extra(topic, m), 10)
        for topic, _, msg_class, _, qos in state:
            node.create_action_subscription(msg_class, topic, lambda m, topic=topic: self._on_state(topic, m), qos)
        node.create_action_subscription(TFMessage, "/tf", self._on_tf, TF_QOS)
        node.create_action_subscription(TFMessage, "/tf_static", self._on_tf_static, TF_STATIC_QOS)

    def _now(self):
        return self.node.get_clock().now().nanoseconds

    def _write(self, topic, msg, t):
        if self._writer is not None:  # under the lock; None once closed (a late callback)
            data = serialize_message(msg)
            self._writer.write(topic, data, t)
            self.bytes += len(data)
            if self.max_bytes is not None and self.bytes >= self.max_bytes:
                self.full = True

    def _thinned(self, key, t):
        """Under the lock: whether `key`'s message at `t` is due (frame_hz), noting it if so."""
        if key in self._last_frame and t - self._last_frame[key] < self.period_ns:
            return False
        self._last_frame[key] = t
        return True

    def _on_frame(self, cam, color, info, depth):
        t = self._now()
        with self._lock:
            if self.full or not self._thinned(cam, t):
                return
            for topic, msg in zip(cam, (color, info, depth), strict=True):
                self._write(topic, msg, t)
            self._counts[cam] += 1

    def _on_stereo(self, pair, msgs):
        t = self._now()
        with self._lock:
            if self.full or not self._thinned(pair, t):
                return
            for topic, msg in zip(pair, msgs, strict=True):
                self._write(topic, msg, t)
            self._stereo_counts[pair] += 1

    @property
    def stereo_pairs(self):
        """Stereo pairs recorded so far (over every pair of topics), or None with none asked for."""
        with self._lock:
            return sum(self._stereo_counts.values()) if self._stereo_counts else None

    def _on_extra(self, topic, msg):
        t = self._now()
        with self._lock:
            if not self.full and self._thinned(topic, t):
                self._write(topic, msg, t)

    def _on_state(self, topic, msg):
        if topic == "/rosout":
            own = getattr(msg, "name", "") == self._own
            if getattr(msg, "level", 0) < (ROSOUT_OWN_MIN_LEVEL if own else ROSOUT_MIN_LEVEL):
                return
        t = self._now()
        with self._lock:
            last = self._last_frame.get(("state", topic))
            if last is not None and t - last < self._state_period_ns[topic]:
                return
            self._last_frame[("state", topic)] = t
            self._write(topic, msg, t)

    def _on_tf(self, msg):
        t = self._now()
        key = tuple(sorted(tr.child_frame_id for tr in msg.transforms))  # each publisher's own set, thinned apart
        with self._lock:
            if t - self._last_tf.get(key, -self.tf_period_ns) < self.tf_period_ns:
                return
            self._last_tf[key] = t
            self._write("/tf", msg, t)

    def _on_tf_static(self, msg):
        with self._lock:
            self._write("/tf_static", msg, self._now())

    def close(self):
        """Finish the bag (its metadata too). Returns how many wrist camera frames it holds."""
        with self._lock:
            if self._writer is not None:
                self._writer.close()
                self._writer = None
            return self._counts[self._wrist]
