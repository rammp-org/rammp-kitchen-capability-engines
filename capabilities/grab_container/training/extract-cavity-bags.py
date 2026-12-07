"""Export decoded wrist frames and timestamp-matched aligned depth from read-only bags."""

import argparse
import json
import sqlite3
from pathlib import Path

from extract_parked import nanoseconds
from rclpy.duration import Duration
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer


def extract(bag, out):
    with sqlite3.connect(f"{bag.resolve().as_uri()}?mode=ro", uri=True) as db:
        ids = dict(db.execute("SELECT name,id FROM topics"))

        def messages(topic, kind):
            query = "SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp"
            return [deserialize_message(row[0], kind) for row in db.execute(query, (ids[topic],))]

        colors = messages("/wrist_camera/color/image_raw", Image)
        depths = messages("/wrist_camera/depth/image_rect_raw", Image)
        info = messages("/wrist_camera/color/camera_info", CameraInfo)[0]
        tf = Buffer(cache_time=Duration(seconds=300))
        for topic, static in (("/tf_static", True), ("/tf", False)):
            fn = tf.set_transform_static if static else tf.set_transform
            for msg in messages(topic, TFMessage):
                for transform in msg.transforms:
                    fn(transform, "recorded")
        out.mkdir(parents=True, exist_ok=True)
        for i, color in enumerate(colors):
            target = out / f"{i:02d}"
            target.mkdir(exist_ok=True)
            nearest = min(depths, key=lambda dep: abs(nanoseconds(dep) - nanoseconds(color)))
            difference = abs(nanoseconds(nearest) - nanoseconds(color)) / 1e6
            assert color.encoding in ("bgr8", "rgb8") and color.step == color.width * 3
            (target / "wrist.bgr").write_bytes(bytes(color.data))
            meta = dict(
                size=[color.width, color.height],
                K=list(info.k),
                color_encoding=color.encoding,
                frame=color.header.frame_id,
                color_stamp_ns=nanoseconds(color),
                depth_stamp_ns=nanoseconds(nearest),
                color_depth_difference_ms=difference,
            )
            if (
                nearest.header.frame_id == color.header.frame_id
                and nearest.encoding == "16UC1"
                and nearest.width == color.width
                and nearest.height == color.height
                and nearest.step == nearest.width * 2
                and not nearest.is_bigendian
            ):
                (target / "depth.u16").write_bytes(bytes(nearest.data))
            when = Time.from_msg(color.header.stamp)
            try:
                pose = tf.lookup_transform("arm_mount", color.header.frame_id, when).transform
            except Exception as error:
                meta["pose_error"] = str(error)
            else:
                t, q = pose.translation, pose.rotation
                meta["arm_mount_T_camera"] = dict(xyz=[t.x, t.y, t.z], quat_xyzw=[q.x, q.y, q.z, q.w])
            (target / "meta.json").write_text(json.dumps({"wrist": meta}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for bag in sorted(args.sources.glob("*/bag/bag_0.db3")):
        extract(bag, args.output / bag.parts[-3].split("_")[-1])


if __name__ == "__main__":
    main()
