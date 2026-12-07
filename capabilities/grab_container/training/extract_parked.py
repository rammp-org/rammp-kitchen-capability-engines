"""Extract the first well-synchronized parked wrist RGB-D pair from today's bag.

Run with ROS Jazzy sourced and system Python through uv.
"""

import argparse
import json
import sqlite3
from pathlib import Path

from rclpy.duration import Duration
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer


def nanoseconds(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def select(bag):
    with sqlite3.connect(f"{bag.resolve().as_uri()}?mode=ro", uri=True) as database:
        ids = dict(database.execute("SELECT name,id FROM topics"))

        def messages(topic, kind, limit):
            query = "SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp LIMIT ?"
            return [deserialize_message(row[0], kind) for row in database.execute(query, (ids[topic], limit))]

        rgb = messages("/wrist_camera/color/image_raw", Image, 4)
        dep = messages("/wrist_camera/depth/image_rect_raw", Image, 4)
        info = messages("/wrist_camera/color/camera_info", CameraInfo, 15)[0]
        tf = Buffer(cache_time=Duration(seconds=60))
        for topic, static, limit in (("/tf_static", True, -1), ("/tf", False, 1200)):
            for message in messages(topic, TFMessage, limit):
                for value in message.transforms:
                    save = tf.set_transform_static if static else tf.set_transform
                    save(value, "recorded")
        eligible = []
        for color in rgb:
            for depth in dep:
                if color.header.frame_id != depth.header.frame_id:
                    continue
                difference = abs(nanoseconds(color) - nanoseconds(depth))
                if difference > 200_000_000:
                    continue
                when = Time.from_msg(color.header.stamp)
                if tf.can_transform("arm_mount", color.header.frame_id, when):
                    eligible.append((difference, when.nanoseconds, color, depth))
        difference, timestamp, color, depth = min(eligible, key=lambda row: row[:2])
        pose = tf.lookup_transform("arm_mount", color.header.frame_id, Time(nanoseconds=timestamp)).transform
    return info, pose, color, depth, difference


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("bag", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    info, pose, color, depth, difference = select(args.bag)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    assert color.encoding in ("bgr8", "rgb8") and color.step == color.width * 3
    assert depth.encoding == "16UC1" and depth.step == depth.width * 2 and not depth.is_bigendian
    assert (color.width, color.height) == (depth.width, depth.height)
    (out / "wrist.bgr").write_bytes(bytes(color.data))
    (out / "depth.u16").write_bytes(bytes(depth.data))
    t, q = pose.translation, pose.rotation
    (out / "meta.json").write_text(
        json.dumps(
            {
                "wrist": {
                    "size": [color.width, color.height],
                    "K": list(info.k),
                    "color_encoding": color.encoding,
                    "color_stamp_ns": nanoseconds(color),
                    "depth_stamp_ns": nanoseconds(depth),
                    "color_depth_difference_ms": difference / 1e6,
                    "frame": color.header.frame_id,
                    "arm_mount_T_camera": {"xyz": [t.x, t.y, t.z], "quat_xyzw": [q.x, q.y, q.z, q.w]},
                }
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
