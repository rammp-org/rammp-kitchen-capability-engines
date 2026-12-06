"""Per-action sqlite3 rosbag plus the run's side files, using the fridge's synchronized-frame recording pattern.

Only action-owned subscriptions are created. No arm commands, subprocesses or idle
subscriptions. Camera sets are sampled together; state and TF are sampled separately.

A run directory (state_dir/runs/<action>_<UTC>_<id>/):
  run.json        params, config, status, result or error + traceback, message counts, files, recording errors
  bag/            the sqlite3 bag (topics in RunBag._subscribe)
  inputs/         files the run read, copied at its start (door.json, the planner's config directory)
  worlds/         every cuRobo world (YAML + metadata JSON) the node wrote during the run, copied at its end
  files/NN_*      every state file the run saved (plans, clearance records) and its detections (JSON, arrays as
                  .npz), numbered in the order they were saved
"""

import json
import math
import shutil
import threading
import time
import traceback
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import message_filters
import numpy as np
import rosbag2_py
import yaml
from action_msgs.msg import GoalStatusArray
from diagnostic_msgs.msg import DiagnosticArray
from rammp_arm_interfaces.msg import EeState, GripperSetpoint, GripperState, StreamStatus
from rammp_common_interfaces.msg import ControlStatus
from rcl_interfaces.msg import Log
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

# Humble may expose uint8 constants as bytes even though Log.level requires int.
LOG_WARN = 30
LOG_ERROR = 40


def _level(value):
    return value[0] if isinstance(value, bytes) else int(value)


SYNC_SLOP_S = 0.05
EVENT_TOPIC = "/microwave_grab/run_event"  # bag-only JSON events, not a live publisher
STATIC_QOS = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL)
LATCHED_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
SETPOINT_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
LOG_QOS = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT)
# The driver's actions a run's motions go through (capability_engine.arm.ACTIONS): their goal status changes mark
# when each motion was accepted, ran and ended
ACTION_STATUS = ("/execute_joint_trajectory", "/go_to_joint_config", "/go_to_joint_configs")
SAM3_KEEP = 32  # primary-camera sets kept to find the one SAM3 segmented (~2 s at 15 Hz, a SAM3 call is 0.4-0.9 s)
SAM3_MATCH_NS = 1_000_000  # the overlay carries its colour frame's own stamp
ARRAY_INLINE = 64  # save(): arrays with more elements go to the .npz
INPUT_MAX_BYTES = 1_000_000  # copy_dir(): larger files are skipped


class RecordingError(Exception):
    """Recording could not start: refuse the action before any motion."""


class _Input(message_filters.SimpleFilter):
    def __init__(self, node, msg_type, topic):
        super().__init__()
        node.create_action_subscription(msg_type, topic, self.signalMessage, qos_profile_sensor_data)


def _qos_yaml(qos):
    def duration(value):
        sec, nsec = divmod(value.nanoseconds, 1_000_000_000)
        return dict(sec=sec, nsec=nsec)

    return yaml.safe_dump(
        [
            dict(
                history=int(qos.history),
                depth=qos.depth,
                reliability=int(qos.reliability),
                durability=int(qos.durability),
                deadline=duration(qos.deadline),
                lifespan=duration(qos.lifespan),
                liveliness=int(qos.liveliness),
                liveliness_lease_duration=duration(qos.liveliness_lease_duration),
                avoid_ros_namespace_conventions=qos.avoid_ros_namespace_conventions,
            )
        ]
    )


def _stamp_ns(msg):
    return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec


def _plain(value, key, arrays):
    """`value` as JSON-able data; numpy arrays of more than ARRAY_INLINE elements moved to `arrays[key]` (named in
    the JSON as "npz:<key>")."""
    if isinstance(value, np.ndarray) and value.size > ARRAY_INLINE:
        arrays[key] = value
        return f"npz:{key}"
    if isinstance(value, dict):
        return {str(k): _plain(v, f"{key}.{k}" if key else str(k), arrays) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v, f"{key}.{i}", arrays) for i, v in enumerate(value)]
    if isinstance(value, np.ndarray | np.generic):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return repr(value)


class RunBag:
    """One action's bag, run.json and side files; close on success, failure, cancellation or exception.

    `camera`: (color, color camera_info, depth), matching the camera used by the action; `cameras`: more such sets
    recorded the same way (take-out: the scene camera its cavity fit uses). `sam3_overlay`: a topic whose every
    message is recorded and whose stamp names the `camera` frame SAM3 segmented: that frame's set is recorded too,
    whatever `frame_hz`. `max_mb`: once the bag holds this much, no more camera sets or overlays go in (state, TF,
    logs and events still do). `worlds`: (directory, file prefix): the cuRobo worlds written there during the run are
    copied into the run at close. Start failures raise; later I/O errors are reported without interrupting arm
    cleanup. Subscriptions are destroyed by the engine's action scope, not here.
    """

    def __init__(
        self,
        node,
        state_dir,
        action,
        params,
        config,
        camera,
        frame_hz=1.0,
        state_hz=25.0,
        cameras=(),
        sam3_overlay=None,
        max_mb=None,
        worlds=None,
    ):
        for name, value in (("bag_frame_hz", frame_hz), ("bag_state_hz", state_hz)):
            if not math.isfinite(value) or value <= 0:
                raise RecordingError(f"{name} must be finite and positive")
        if max_mb is not None and (not math.isfinite(max_mb) or max_mb <= 0):
            raise RecordingError("bag_max_mb must be finite and positive")
        self.node = node
        self.cameras = list(dict.fromkeys([tuple(camera), *(tuple(c) for c in cameras)]))
        self.camera = self.cameras[0]
        self.frame_period, self.state_period = 1 / frame_hz, 1 / state_hz
        self.sam3_overlay, self.worlds = sam3_overlay, worlds
        self.max_bytes = None if max_mb is None else int(max_mb * 1e6)
        self._lock, self._last, self.counts = threading.Lock(), {}, {}
        self._writer, self._closed, self.result = None, False, None
        self._failed = False  # a bag write failed: nothing more goes in
        self.errors, self.file_errors, self.files = [], [], []
        self.bytes, self.capped, self.sam3_frames, self.sam3_missed = 0, False, 0, 0
        self._recent, self._written = deque(maxlen=SAM3_KEEP), deque(maxlen=4 * SAM3_KEEP)
        self._file_lock, self._seq, self._syncs = threading.Lock(), 0, []
        self._wall_start_ns = time.time_ns()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.run_dir = Path(state_dir) / "runs" / f"{action}_{stamp}_{uuid.uuid4().hex[:8]}"
        self.path = self.run_dir / "bag"
        self.metadata = dict(
            action=action,
            params=params,
            config=config,
            camera=list(self.camera),
            cameras=[list(c) for c in self.cameras],
            sam3_overlay=sam3_overlay,
            started_ns=self._now(),
            frame_hz=frame_hz,
            state_hz=state_hz,
            max_mb=max_mb,
        )
        try:
            self.run_dir.mkdir(parents=True, exist_ok=False)
            self._writer = rosbag2_py.SequentialWriter()
            self._writer.open(
                rosbag2_py.StorageOptions(uri=str(self.path), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("cdr", "cdr"),
            )
            self._subscribe()
            self.event("started", self.metadata)
            if self.errors:
                raise RecordingError("; ".join(self.errors))
            self._save_metadata(dict(self.metadata, status="running"))
        except Exception as exc:
            self.close(exc)
            raise RecordingError(f"cannot start run bag at {self.path}: {exc}") from exc

    def _now(self):
        return self.node.get_clock().now().nanoseconds

    def _topic(self, topic, msg_type, qos):
        self._writer.create_topic(
            rosbag2_py.TopicMetadata(
                name=topic, type=msg_type, serialization_format="cdr", offered_qos_profiles=_qos_yaml(qos)
            )
        )
        self.counts[topic] = 0

    def _subscribe(self):
        for index, camera in enumerate(self.cameras):
            for topic, name in zip(camera, ("Image", "CameraInfo", "Image"), strict=True):
                self._topic(topic, f"sensor_msgs/msg/{name}", qos_profile_sensor_data)
            inputs = [
                _Input(self.node, cls, topic) for cls, topic in zip((Image, CameraInfo, Image), camera, strict=True)
            ]
            sync = message_filters.ApproximateTimeSynchronizer(inputs, 10, SYNC_SLOP_S)
            sync.registerCallback(lambda color, info, depth, index=index: self._on_frame(index, color, info, depth))
            self._syncs.append(sync)
        state = self.state_period
        streams = [
            ("/joint_states", "sensor_msgs/msg/JointState", JointState, qos_profile_sensor_data, state),
            ("/ee_state", "rammp_arm_interfaces/msg/EeState", EeState, qos_profile_sensor_data, state),
            ("/gripper_state", "rammp_arm_interfaces/msg/GripperState", GripperState, qos_profile_sensor_data, state),
            # what this node commanded the gripper (50 Hz while it moves)
            ("/setpoint/gripper", "rammp_arm_interfaces/msg/GripperSetpoint", GripperSetpoint, SETPOINT_QOS, state),
            # who holds the arm, e-stop; which streaming controller is open: every change
            ("/control_status", "rammp_common_interfaces/msg/ControlStatus", ControlStatus, LATCHED_QOS, 0),
            ("/stream_status", "rammp_arm_interfaces/msg/StreamStatus", StreamStatus, LATCHED_QOS, 0),
            *(
                (f"{action}/_action/status", "action_msgs/msg/GoalStatusArray", GoalStatusArray, LATCHED_QOS, 0)
                for action in ACTION_STATUS
            ),
            ("/tf", "tf2_msgs/msg/TFMessage", TFMessage, QoSProfile(depth=100), 0.1),
            ("/tf_static", "tf2_msgs/msg/TFMessage", TFMessage, STATIC_QOS, 0),
            ("/arm/robot_description", "std_msgs/msg/String", String, STATIC_QOS, 0),
            ("/diagnostics", "diagnostic_msgs/msg/DiagnosticArray", DiagnosticArray, LOG_QOS, 1.0),
            ("/rosout", "rcl_interfaces/msg/Log", Log, LOG_QOS, 0),
        ]
        get_name = getattr(self.node, "get_name", None)
        if get_name is not None:  # the engine's own status JSON (1 Hz and every progress change): the run's phases
            streams.append((f"/{get_name()}/status", "std_msgs/msg/String", String, QoSProfile(depth=10), 0))
        if self.sam3_overlay:
            # volatile: not the last run's latched overlay
            streams.append((self.sam3_overlay, "sensor_msgs/msg/Image", Image, QoSProfile(depth=10), 0))
        for topic, type_name, cls, qos, period in streams:
            self._topic(topic, type_name, qos)
            self.node.create_action_subscription(
                cls, topic, lambda msg, topic=topic, period=period: self._on_message(topic, msg, period), qos
            )
        self._topic(EVENT_TOPIC, "std_msgs/msg/String", QoSProfile(depth=1))

    def _due(self, key, period):
        now = time.monotonic()
        if period and key in self._last and now - self._last[key] < period:
            return False
        self._last[key] = now
        return True

    def _write(self, topic, message, stamp):
        # Caller holds the lock. A late callback after close must never touch the writer.
        if self._closed or self._writer is None or self._failed:
            return
        try:
            data = serialize_message(message)
            self._writer.write(topic, data, stamp)
            self.counts[topic] += 1
            self.bytes += len(data)
        except Exception as exc:
            self._failed = True
            self.errors.append(f"write {topic}: {exc}")

    def _full(self):
        """Caller holds the lock: whether max_mb stops camera sets and overlays (noted once, as an event)."""
        if self.max_bytes is not None and self.bytes >= self.max_bytes and not self.capped:
            self.capped = True
            note = dict(status="frames_capped", detail=dict(bytes=self.bytes, max_mb=self.metadata["max_mb"]))
            self._write(EVENT_TOPIC, String(data=json.dumps(note)), self._now())
        return self.capped

    def _write_set(self, index, msgs):
        stamp = self._now()
        for topic, msg in zip(self.cameras[index], msgs, strict=True):
            self._write(topic, msg, stamp)
        if index == 0:
            self._written.append(_stamp_ns(msgs[0]))

    def _on_frame(self, index, color, info, depth):
        with self._lock:
            if self._closed:
                return
            if index == 0 and self.sam3_overlay:
                self._recent.append((_stamp_ns(color), (color, info, depth)))
            if self._full() or not self._due(("camera", index), self.frame_period):
                return
            self._write_set(index, (color, info, depth))

    def _on_sam3(self, overlay):
        """Caller holds the lock: the primary camera's set SAM3 segmented (the overlay's stamp), if not in yet."""
        target = _stamp_ns(overlay)
        if target in self._written:
            return
        match = min(self._recent, key=lambda item: abs(item[0] - target), default=None)
        if match is None or abs(match[0] - target) > SAM3_MATCH_NS:
            self.sam3_missed += 1
            return
        self._write_set(0, match[1])
        self.sam3_frames += 1

    def _on_message(self, topic, msg, period):
        # Keep this node's full log and all nodes' warnings/errors, without thinning.
        if topic == "/rosout" and _level(msg.level) < LOG_WARN and msg.name != self.node.get_logger().name:
            return
        key = topic
        if topic == "/tf":
            key = (topic, tuple(sorted((t.header.frame_id, t.child_frame_id) for t in msg.transforms)))
        # Never thin away an error diagnostic.
        if topic == "/diagnostics" and any(_level(s.level) >= 2 for s in msg.status):
            period = 0
        with self._lock:
            if self._closed or not self._due(key, period):
                return
            if topic == self.sam3_overlay:
                if self._full():
                    return
                self._on_sam3(msg)
            self._write(topic, msg, self._now())

    def event(self, status, detail):
        with self._lock:
            self._write(EVENT_TOPIC, String(data=json.dumps(dict(status=status, detail=detail))), self._now())

    # -- side files: never raise (a recording problem must not stop the run or its cleanup) -------------------------

    def _file(self, relative, write):
        """Write run_dir/`relative` with write(path); listed in run.json's files, or its error in recording_errors."""
        try:
            if self._closed:
                raise RuntimeError("the run is closed")
            path = self.run_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            write(path)
            self.files.append(str(relative))
            return path
        except Exception as exc:  # noqa: BLE001 -- reported, never raised
            self.file_errors.append(f"{relative}: {exc}")
            return None

    def _numbered(self, name):
        with self._file_lock:
            self._seq += 1
            return f"files/{self._seq:02d}_{str(name).strip('/').replace('/', '_')}"

    def save_text(self, name, text):
        """`text` (a state file the node saved, e.g. plans/x.json) as files/NN_<name>, in save order."""
        relative = self._numbered(name)
        if self._file(relative, lambda path: path.write_text(text)) is not None:
            self.event("file", dict(file=relative))

    def save(self, name, data):
        """`data` (dicts, lists, numbers, numpy) as files/NN_<name>.json; arrays of more than ARRAY_INLINE elements
        (images, masks, depth) go to files/NN_<name>.npz, named in the JSON as "npz:<key>"."""
        relative = self._numbered(name)
        arrays = {}
        try:
            text = json.dumps(_plain(data, "", arrays), indent=1)
        except Exception as exc:  # noqa: BLE001 -- reported, never raised
            self.file_errors.append(f"{relative}.json: {exc}")
            return
        if arrays:
            self._file(f"{relative}.npz", lambda path: np.savez_compressed(path, **arrays))
        if self._file(f"{relative}.json", lambda path: path.write_text(text)) is not None:
            self.event("file", dict(file=f"{relative}.json"))

    def copy_file(self, source, relative):
        """A file the run reads (e.g. door.json) as run_dir/`relative`; a missing file is noted, not an error."""
        source = Path(source)
        if not source.is_file():
            self.metadata.setdefault("inputs_missing", []).append(str(source))
            return None
        return self._file(relative, lambda path: shutil.copy2(source, path))

    def copy_dir(self, source, relative):
        """The regular files of directory `source` (not its subdirectories; each at most INPUT_MAX_BYTES) into
        run_dir/`relative`."""
        source = Path(source)
        if not source.is_dir():
            self.metadata.setdefault("inputs_missing", []).append(str(source))
            return
        for path in sorted(source.iterdir()):
            if path.is_file() and path.stat().st_size <= INPUT_MAX_BYTES:
                self.copy_file(path, f"{relative}/{path.name}")

    def _copy_worlds(self):
        """The cuRobo world files (`worlds`: directory, prefix) written since the run started, into worlds/."""
        if not self.worlds or not self.run_dir.is_dir():
            return
        directory, prefix = Path(self.worlds[0]), self.worlds[1]
        try:
            found = [
                p
                for p in directory.glob(f"{prefix}*")
                if p.is_file() and p.suffix in (".yaml", ".json") and p.stat().st_mtime_ns >= self._wall_start_ns
            ]
        except OSError as exc:
            self.file_errors.append(f"worlds in {directory}: {exc}")
            return
        for path in sorted(found, key=lambda p: p.stat().st_mtime_ns):
            self.copy_file(path, f"worlds/{path.name}")

    def _save_metadata(self, metadata):
        temporary = self.run_dir / "run.json.tmp"
        temporary.write_text(json.dumps(metadata, indent=2))
        temporary.replace(self.run_dir / "run.json")

    def close(self, error=None):
        if self._closed:
            return
        self._copy_worlds()  # before closing: copy_file refuses once closed
        with self._lock:
            if self._closed:
                return
            status = (
                "succeeded" if error is None else ("cancelled" if type(error).__name__ == "Cancelled" else "failed")
            )
            outcome = dict(status=status, result=self.result, finished_ns=self._now())
            if error is not None:
                outcome.update(
                    error_type=type(error).__name__,
                    error=str(error),
                    traceback="".join(traceback.format_exception(type(error), error, error.__traceback__)),
                )
                # Synchronous copy: the engine may emit its failure log only after execute returns.
                self._write(
                    "/rosout",
                    Log(
                        stamp=self.node.get_clock().now().to_msg(),
                        level=LOG_ERROR,
                        name=self.node.get_logger().name,
                        msg=str(error),
                    ),
                    self._now(),
                )
            self._write(EVENT_TOPIC, String(data=json.dumps(outcome)), self._now())
            self._closed = True
            if self._writer is not None:
                try:
                    self._writer.close()
                except Exception as exc:
                    self.errors.append(f"close: {exc}")
                finally:
                    self._writer = None
            metadata = dict(
                self.metadata,
                **outcome,
                counts=dict(self.counts),
                bag_mb=round(self.bytes / 1e6, 1),
                frames_capped=self.capped,
                sam3_frames=self.sam3_frames,
                sam3_frames_missed=self.sam3_missed,
                files=list(self.files),
                recording_errors=self.recording_errors,
            )
            try:
                self._save_metadata(metadata)
            except Exception as exc:
                self.errors.append(f"run.json: {exc}")
        if self.recording_errors:
            self.node.get_logger().error(
                f"Run recording incomplete at {self.run_dir}: {'; '.join(self.recording_errors)}"
            )

    @property
    def recording_errors(self):
        return self.errors + self.file_errors

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(exc)
        return False
