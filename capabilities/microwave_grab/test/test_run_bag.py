"""Real rosbag write/read tests with synthetic messages; no ROS graph or arm commands."""

# ROS imports follow optional-dependency checks so pure planning tests can run without ROS.
# ruff: noqa: E402

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

rosbag2_py = pytest.importorskip("rosbag2_py")
pytest.importorskip("message_filters")
from builtin_interfaces.msg import Time
from rcl_interfaces.msg import Log
from rclpy.clock import Clock
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String

SPEC = importlib.util.spec_from_file_location("microwave_run_bag", Path(__file__).parents[1] / "microwave_grab/bag.py")
bag = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bag)
CAMERA = ("/test/color", "/test/info", "/test/depth")
SCENE = ("/scene/color", "/scene/info", "/scene/depth")
OVERLAY = "/test/sam3_overlay"
# the node's recording settings, for the capability-level tests
CFG = dict(
    record_bag=True,
    bag_frame_hz=1.0,
    bag_state_hz=25.0,
    bag_max_mb=500.0,
    wrist_topics=["/wrist/color", "/wrist/depth", "/wrist/info"],
    camera_info_topic="/scene/info",
    depth_topic="/scene/depth",
)


def inputs(tmp_path):
    """The files a run reads (door.json, the planner's config directory) and the worlds directory, as node params."""
    curobo = tmp_path / "robot/curobo"
    curobo.mkdir(parents=True, exist_ok=True)
    (curobo / "planner.yaml").write_text("robot: robot.yaml\n")
    (curobo / "robot.yaml").write_text("robot_cfg: {}\n")
    (tmp_path / "door.json").write_text('{"hinge": [0.1, 0.2, 0.3]}')
    (tmp_path / "worlds").mkdir(exist_ok=True)
    return dict(
        door_geometry_file=str(tmp_path / "door.json"),
        planner_config=str(curobo / "planner.yaml"),
        worlds_dir=str(tmp_path / "worlds"),
    )


class Node:
    def __init__(self):
        self.callbacks = {}
        self.logger = SimpleNamespace(name="recording_test", error=Mock(), info=Mock())

    def create_action_subscription(self, cls, topic, callback, qos):
        self.callbacks[topic] = callback

    def get_clock(self):
        return Clock()

    def get_logger(self):
        return self.logger


def recorder(tmp_path, node=None, **kwargs):
    return bag.RunBag(node or Node(), tmp_path, "take_out", {"execute": False}, {"mock": True}, CAMERA, **kwargs)


def messages(sec=1):
    color = Image(height=3, width=4, encoding="rgb8", step=12, data=bytes(36))
    depth = Image(height=3, width=4, encoding="16UC1", step=8, data=bytes(24))
    info = CameraInfo(height=3, width=4)
    for msg in (color, info, depth):
        msg.header.stamp = Time(sec=sec)
        msg.header.frame_id = "test_optical"
    return color, info, depth


def read(rec):
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(rec.path), storage_id="sqlite3"), rosbag2_py.ConverterOptions("cdr", "cdr")
    )
    topics = {t.name: t for t in reader.get_all_topics_and_types()}
    records = []
    while reader.has_next():
        records.append(reader.read_next())
    return topics, records


def test_camera_pairs_sampled_together_and_state_saved(tmp_path, monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(bag.time, "monotonic", lambda: clock[0])
    node = Node()
    with recorder(tmp_path, node) as rec:
        for topic, msg in zip(CAMERA, messages(), strict=True):
            node.callbacks[topic](msg)
        clock[0] += 0.1
        for topic, msg in zip(CAMERA, messages(2), strict=True):
            node.callbacks[topic](msg)
        clock[0] += 1.0
        for topic, msg in zip(CAMERA, messages(3), strict=True):
            node.callbacks[topic](msg)
        node.callbacks["/joint_states"](JointState(name=["arm_joint_1"], position=[0.3]))
        node.callbacks["/rosout"](Log(level=40, name="other_node", msg="test driver error"))
        rec.result = {"executed": False}
    topics, data = read(rec)
    for topic in CAMERA:
        assert sum(t == topic for t, _, _ in data) == 2
    colors = [deserialize_message(raw, Image) for t, raw, _ in data if t == CAMERA[0]]
    assert [m.header.stamp.sec for m in colors] == [1, 3]
    assert all(m.encoding == "rgb8" and len(m.data) == 36 for m in colors)
    joints = [deserialize_message(raw, JointState) for t, raw, _ in data if t == "/joint_states"]
    assert list(joints[0].position) == [0.3]
    assert "durability: 1" in topics["/tf_static"].offered_qos_profiles
    metadata = json.loads((rec.run_dir / "run.json").read_text())
    assert metadata["status"] == "succeeded"
    assert metadata["counts"][CAMERA[0]] == 2
    assert metadata["result"] == {"executed": False}
    assert (rec.path / "metadata.yaml").exists()


def test_failure_written_synchronously_and_bag_closed(tmp_path):
    rec = recorder(tmp_path)
    with pytest.raises(RuntimeError, match="detection failed"), rec:
        raise RuntimeError("detection failed")
    _, data = read(rec)
    logs = [deserialize_message(raw, Log) for t, raw, _ in data if t == "/rosout"]
    assert logs[-1].level == 40 and logs[-1].msg == "detection failed"
    events = [json.loads(deserialize_message(raw, String).data) for t, raw, _ in data if t == bag.EVENT_TOPIC]
    assert events[-1]["status"] == "failed"
    assert "RuntimeError" in events[-1]["traceback"]
    assert json.loads((rec.run_dir / "run.json").read_text())["status"] == "failed"


def test_cancellation_closed_and_late_callbacks_ignored(tmp_path):
    class Cancelled(Exception):
        pass

    rec = recorder(tmp_path)
    with pytest.raises(Cancelled), rec:
        raise Cancelled("cancelled by user")
    before = dict(rec.counts)
    rec._on_frame(0, *messages())
    rec._on_message("/joint_states", JointState(), 0)
    rec.close()
    assert rec.counts == before
    assert json.loads((rec.run_dir / "run.json").read_text())["status"] == "cancelled"
    read(rec)


@pytest.mark.parametrize("rate", [0.0, -1.0, float("nan"), float("inf")])
@pytest.mark.parametrize("key", ["frame_hz", "state_hz"])
def test_invalid_rates_refuse_before_creating_bag(tmp_path, key, rate):
    with pytest.raises(bag.RecordingError, match="positive"):
        recorder(tmp_path, **{key: rate})
    assert not list(tmp_path.iterdir())


def test_mismatched_camera_frames_not_recorded(tmp_path):
    node = Node()
    with recorder(tmp_path, node) as rec:
        color, info, depth = messages()
        depth.header.stamp.sec = 3
        for topic, msg in zip(CAMERA, (color, info, depth), strict=True):
            node.callbacks[topic](msg)
    assert rec.counts[CAMERA[0]] == 0


def test_io_failure_does_not_interrupt_cleanup(tmp_path):
    rec = recorder(tmp_path)
    actual = rec._writer
    rec._writer = Mock()
    rec._writer.write.side_effect = OSError("disk full")
    rec._on_message("/joint_states", JointState(), 0)
    rec.close(RuntimeError("original error"))
    actual.close()
    assert any("disk full" in e for e in rec.errors)
    metadata = json.loads((rec.run_dir / "run.json").read_text())
    assert metadata["error"] == "original error"
    assert metadata["recording_errors"]
    rec.node.get_logger().error.assert_called_once()


def test_start_failure_refuses_before_subscriptions(tmp_path, monkeypatch):
    writer = Mock()
    writer.open.side_effect = OSError("read-only storage")
    monkeypatch.setattr(rosbag2_py, "SequentialWriter", lambda: writer)
    node = Node()
    with pytest.raises(bag.RecordingError, match="read-only storage"):
        recorder(tmp_path, node)
    assert not node.callbacks


def test_run_names_unique_and_info_logs_filtered(tmp_path):
    first, second = recorder(tmp_path), recorder(tmp_path)
    assert first.path != second.path
    first._on_message("/rosout", Log(level=20, name="other_node", msg="routine"), 0)
    first._on_message("/rosout", Log(level=30, name="other_node", msg="warning"), 0)
    first._on_message("/rosout", Log(level=20, name="recording_test", msg="stage"), 0)
    first.close()
    second.close()
    assert first.counts["/rosout"] == 2


@pytest.mark.parametrize("action", ["place", "take_out"])
def test_capability_records_mock_run_without_arm_access(tmp_path, action):
    module = pytest.importorskip("microwave_grab.microwave_grab_node")
    node = Node()
    node.cfg = dict(CFG, allow_execute=False, **inputs(tmp_path))
    node.state_dir, node.mock = tmp_path, True
    node._execute_behavior = lambda *args: module.Capability._execute_behavior(node, *args)
    result = module.Capability.execute(node, action, {"execute": True}, Mock())
    assert result["mock"] and not result["executed"]
    assert Path(result["bag_path"]).exists()
    data = json.loads((Path(result["bag_path"]).parent / "run.json").read_text())
    assert data["status"] == "succeeded"
    assert data["camera"][0] == (
        "/wrist/color" if action == "take_out" else module.microwave_detection.SAM3_IMAGE_TOPIC
    )


def test_capability_failure_finalizes_bag(tmp_path):
    module = pytest.importorskip("microwave_grab.microwave_grab_node")
    node = Node()
    node.cfg = dict(CFG, **inputs(tmp_path))
    node.state_dir = tmp_path
    node._execute_behavior = Mock(side_effect=RuntimeError("test action failure"))
    with pytest.raises(RuntimeError, match="test action failure"):
        module.Capability.execute(node, "take_out", {}, Mock())
    files = list(tmp_path.glob("runs/*/run.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_text())["status"] == "failed"
    assert (files[0].parent / "bag/metadata.yaml").exists()


def test_error_diagnostics_not_throttled_with_humble_byte_levels(tmp_path, monkeypatch):
    from diagnostic_msgs.msg import DiagnosticStatus

    monkeypatch.setattr(bag.time, "monotonic", lambda: 10.0)
    status = DiagnosticStatus()
    status.level = bytes([2]) if isinstance(status.level, bytes) else 2
    rec = recorder(tmp_path)
    rec._on_message("/diagnostics", bag.DiagnosticArray(), 1.0)
    rec._on_message("/diagnostics", bag.DiagnosticArray(), 1.0)
    error = bag.DiagnosticArray(status=[status])
    rec._on_message("/diagnostics", error, 1.0)
    rec._on_message("/diagnostics", error, 1.0)
    rec.close()
    assert rec.counts["/diagnostics"] == 3


def overlay(sec):
    msg = Image(height=3, width=4, encoding="rgb8", step=12, data=bytes(36))
    msg.header.stamp = Time(sec=sec)
    return msg


def send(node, topics, sec):
    for topic, msg in zip(topics, messages(sec), strict=True):
        node.callbacks[topic](msg)


def test_take_out_records_the_scene_camera_and_every_sam3_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(bag.time, "monotonic", lambda: 10.0)  # one frame period: only the first sets are sampled
    node = Node()
    with recorder(tmp_path, node, cameras=[SCENE], sam3_overlay=OVERLAY) as rec:
        for sec in (1, 2, 3):
            send(node, CAMERA, sec)
            send(node, SCENE, sec)
        node.callbacks[OVERLAY](overlay(2))  # SAM3 segmented the wrist frame at 2 s
        node.callbacks[OVERLAY](overlay(2))  # the same frame again: its set is not written twice
        node.callbacks[OVERLAY](overlay(9))  # no such frame buffered
    _, data = read(rec)

    def stamps(topic):
        return [deserialize_message(raw, Image).header.stamp.sec for t, raw, _ in data if t == topic]

    assert stamps(CAMERA[0]) == [1, 2] and stamps(CAMERA[2]) == [1, 2]
    assert stamps(SCENE[0]) == [1] and stamps(SCENE[2]) == [1]
    assert stamps(OVERLAY) == [2, 2, 9]
    metadata = json.loads((rec.run_dir / "run.json").read_text())
    assert (metadata["sam3_frames"], metadata["sam3_frames_missed"]) == (1, 1)
    assert metadata["cameras"] == [list(CAMERA), list(SCENE)]
    assert metadata["camera"] == list(CAMERA)


def test_max_mb_stops_camera_sets_but_not_state(tmp_path, monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(bag.time, "monotonic", lambda: clock[0])
    node = Node()
    with recorder(tmp_path, node, max_mb=500.0, sam3_overlay=OVERLAY) as rec:
        rec.max_bytes = rec.bytes + 50  # the first camera set fills it
        for sec in (1, 2, 3):
            send(node, CAMERA, sec)
            clock[0] += 2.0
        node.callbacks[OVERLAY](overlay(3))
        node.callbacks["/joint_states"](JointState(name=["arm_joint_1"], position=[0.3]))
    _, data = read(rec)
    assert rec.counts[CAMERA[0]] == 1 and rec.counts[OVERLAY] == 0 and rec.counts["/joint_states"] == 1
    events = [json.loads(deserialize_message(raw, String).data) for t, raw, _ in data if t == bag.EVENT_TOPIC]
    assert [e["status"] for e in events].count("frames_capped") == 1
    metadata = json.loads((rec.run_dir / "run.json").read_text())
    assert metadata["frames_capped"] and metadata["bag_mb"] >= 0


@pytest.mark.parametrize("max_mb", [0.0, -1.0, float("nan")])
def test_invalid_max_mb_refuses_before_creating_bag(tmp_path, max_mb):
    with pytest.raises(bag.RecordingError, match="bag_max_mb"):
        recorder(tmp_path, max_mb=max_mb)
    assert not list(tmp_path.iterdir())


def test_arm_commands_control_and_engine_status_recorded(tmp_path):
    node = Node()
    node.get_name = lambda: "microwave_grab"
    with recorder(tmp_path, node) as rec:
        node.callbacks["/microwave_grab/status"](String(data='{"phase": "detect"}'))
        node.callbacks["/control_status"](bag.ControlStatus(owned=True, owner_id="microwave_grab"))
        node.callbacks["/stream_status"](bag.StreamStatus(open=True, controller="joint_impedance"))
        node.callbacks["/execute_joint_trajectory/_action/status"](bag.GoalStatusArray())
        node.callbacks["/setpoint/gripper"](bag.GripperSetpoint(position=0.5))
    topics, _ = read(rec)
    for topic in (
        "/microwave_grab/status",
        "/control_status",
        "/stream_status",
        "/execute_joint_trajectory/_action/status",
        "/setpoint/gripper",
    ):
        assert rec.counts[topic] == 1, topic
    assert "durability: 1" in topics["/control_status"].offered_qos_profiles


def test_side_files_numbered_arrays_in_npz_and_new_worlds_copied_on_failure(tmp_path):
    worlds = tmp_path / "worlds"
    worlds.mkdir()
    old = worlds / "microwave_grab_old.yaml"
    old.write_text("obstacles: []")
    os.utime(old, ns=(0, 0))  # written before the run
    rec = recorder(tmp_path / "state", worlds=(str(worlds), "microwave_grab_"))
    (worlds / "microwave_grab_a.yaml").write_text("obstacles: []")
    (worlds / "microwave_grab_a.json").write_text("{}")
    (worlds / "box_opening_b.yaml").write_text("obstacles: []")  # another capability's
    scene = dict(depth_m=np.ones((10, 10), np.float32), mask=np.zeros((10, 10), bool), K=np.eye(3))
    rec.save("cavity_locate", dict(point=np.array([1.0, 2.0, 3.0]), scene=scene, body=None))
    rec.save_text("plans/take_out_x.json", '{"a": 1}')
    (tmp_path / "door.json").write_text("{}")
    rec.copy_file(tmp_path / "door.json", "inputs/door.json")
    rec.copy_file(tmp_path / "missing.json", "inputs/missing.json")
    with pytest.raises(RuntimeError, match="refused"), rec:
        raise RuntimeError("refused")
    rec.save_text("late.json", "{}")  # after close: reported, never raised
    run = rec.run_dir
    located = json.loads((run / "files/01_cavity_locate.json").read_text())
    assert located["point"] == [1.0, 2.0, 3.0] and located["scene"]["K"] == np.eye(3).tolist()
    assert located["scene"]["depth_m"] == "npz:scene.depth_m"
    arrays = np.load(run / "files/01_cavity_locate.npz")
    assert arrays["scene.mask"].dtype == bool and arrays["scene.depth_m"].shape == (10, 10)
    assert (run / "files/02_plans_take_out_x.json").read_text() == '{"a": 1}'
    assert (run / "inputs/door.json").exists()
    assert sorted(p.name for p in (run / "worlds").iterdir()) == ["microwave_grab_a.json", "microwave_grab_a.yaml"]
    metadata = json.loads((run / "run.json").read_text())
    assert metadata["status"] == "failed"
    assert metadata["inputs_missing"] == [str(tmp_path / "missing.json")]
    assert "worlds/microwave_grab_a.yaml" in metadata["files"] and metadata["recording_errors"] == []
    assert any("late.json" in e for e in rec.recording_errors)
    _, data = read(rec)
    files = [json.loads(deserialize_message(raw, String).data) for t, raw, _ in data if t == bag.EVENT_TOPIC]
    assert [e["detail"]["file"] for e in files if e["status"] == "file"] == [
        "files/01_cavity_locate.json",
        "files/02_plans_take_out_x.json",
    ]


def test_capability_take_out_keeps_inputs_saves_detections_and_worlds_when_refused(tmp_path):
    module = pytest.importorskip("microwave_grab.microwave_grab_node")
    node = Node()
    node.cfg = dict(CFG, allow_execute=False, **inputs(tmp_path))
    node.state_dir, node.mock = tmp_path / "state", False

    def behavior(action_id, params, ctx):
        module.Capability._save(node, "plans/take_out_1.json", {"q0": np.zeros(7)})
        module.Capability._save(node, "last_clearance.json", {"phase": "line in", "distance_mm": 7.6})
        module.Capability._run_save(node, "cavity_grasp", {"tool_z": 0.1})
        (tmp_path / "worlds/microwave_grab_abc.yaml").write_text("obstacles: []")
        raise module.place_motion.Refused("the hand does not fit the cavity")

    node._execute_behavior = behavior
    with pytest.raises(module.place_motion.Refused):
        module.Capability.execute(node, "take_out", {"execute": True}, Mock())
    assert node._run is None
    (run,) = (tmp_path / "state/runs").iterdir()
    metadata = json.loads((run / "run.json").read_text())
    assert metadata["status"] == "failed" and "does not fit" in metadata["error"]
    assert metadata["cameras"] == [
        ["/wrist/color", "/wrist/info", "/wrist/depth"],
        [module.microwave_detection.SAM3_IMAGE_TOPIC, "/scene/info", "/scene/depth"],
    ]
    assert metadata["sam3_overlay"] == module.rim_detection.OVERLAY_TOPIC
    for name in (
        "inputs/door.json",
        "inputs/curobo/planner.yaml",
        "inputs/curobo/robot.yaml",
        "worlds/microwave_grab_abc.yaml",
        "files/01_plans_take_out_1.json",
        "files/02_last_clearance.json",
        "files/03_cavity_grasp.json",
    ):
        assert (run / name).is_file(), name
    assert json.loads((run / "files/01_plans_take_out_1.json").read_text()) == {"q0": [0.0] * 7}
    assert (tmp_path / "state/plans/take_out_1.json").is_file()  # the state file itself, as before
