"""Scene-camera frames at HZ between T0 and T1 (unix s) from a rosbag2, with what the line-up guide needs at each
frame's stamp (tools/render_bag.py replays them): odom <- base_link, base_link <- the camera's optical frame and
arm_mount, odom3d's latest 3D objects with base_link <- their frame at their stamp, and the depth frame paired with it
(16-bit mm PNG). -> OUT/f_<i>.jpg, d_<i>.png, frames.json. Run in an image with rosbag2 and the RAMMP interfaces
(place_container's), the bag mounted. usage: extract_frames.py BAG OUT T0 T1 [HZ]"""

import json
import os
import sys

import numpy as np
import tf2_ros
from PIL import Image
from rclpy.duration import Duration
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
from rosidl_runtime_py.utilities import get_message

bag, out, t0, t1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
hz = float(sys.argv[5]) if len(sys.argv) > 5 else 8.0
os.makedirs(out, exist_ok=True)
want = [
    "/scene_camera/depth/image_rect_raw",
    "/scene_camera/color/image_raw",
    "/scene_camera/color/camera_info",
    "/tf",
    "/tf_static",
    "/perception/object_detections",
]
r = SequentialReader()
r.open(StorageOptions(uri=bag, storage_id="sqlite3"), ConverterOptions("cdr", "cdr"))
types = {t.name: t.type for t in r.get_all_topics_and_types()}
buf = tf2_ros.Buffer(cache_time=Duration(seconds=900))
r.set_filter(StorageFilter(topics=["/tf_static"]))  # latched once at the start: read it first, then seek
while r.has_next():
    topic, data, ts = r.read_next()
    for tr in deserialize_message(data, get_message(types[topic])).transforms:
        buf.set_transform_static(tr, "bag")
r = SequentialReader()
r.open(StorageOptions(uri=bag, storage_id="sqlite3"), ConverterOptions("cdr", "cdr"))
r.set_filter(StorageFilter(topics=want))
r.seek(int((t0 - 20) * 1e9))


def M(tr):
    q, p = tr.transform.rotation, tr.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def look(a, b, st):
    try:
        return M(buf.lookup_transform(a, b, Time(seconds=st))).tolist()
    except Exception:
        try:
            return M(buf.lookup_transform(a, b, Time())).tolist()
        except Exception:
            return None


K, frames, last_obj, next_t, pending, last_depth = None, [], None, t0, [], None
while r.has_next():
    topic, data, ts = r.read_next()
    tb = ts * 1e-9
    if tb > t1 + 2:
        break
    msg = deserialize_message(data, get_message(types[topic]))
    if topic in ("/tf", "/tf_static"):
        for tr in msg.transforms:
            (buf.set_transform_static if topic == "/tf_static" else buf.set_transform)(tr, "bag")
        continue
    if topic.endswith("camera_info"):
        K = np.array(msg.k).reshape(3, 3).tolist()
        size = [msg.width, msg.height]
        continue
    st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    if topic == "/perception/object_detections":
        T = look("base_link", msg.header.frame_id, st)
        objs = []
        for o in msg.objects:
            if not o.has_pose or T is None:
                continue
            p, q = o.pose.position, o.pose.orientation
            objs.append(
                dict(
                    cls=o.perception_class,
                    id=o.instance_id,
                    p=[p.x, p.y, p.z],
                    q=[q.x, q.y, q.z, q.w],
                    size=[o.size.x, o.size.y, o.size.z],
                    state=int(o.state),
                )
            )
        last_obj = dict(stamp=st, frame=msg.header.frame_id, base_T_frame=T, objects=objs)
        continue
    if topic.endswith("depth/image_rect_raw"):
        last_depth = (st, msg)
        continue
    if st < next_t or st > t1:
        continue
    next_t = st + 1.0 / hz
    col = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[:, :, :3]
    if msg.encoding.lower().startswith("bgr"):
        col = col[:, :, ::-1]
    i = len(frames)
    Image.fromarray(col).save(f"{out}/f_{i:04d}.jpg", quality=88)
    dst = None
    if last_depth is not None and abs(last_depth[0] - st) < 0.1:
        dm = last_depth[1]
        dst = last_depth[0]
        dep = np.frombuffer(dm.data, np.uint16 if dm.encoding in ("16UC1", "mono16") else np.float32).reshape(
            dm.height, dm.width
        )
        if dep.dtype != np.uint16:
            dep = np.nan_to_num(dep * 1000).astype(np.uint16)
        Image.fromarray(dep).save(f"{out}/d_{i:04d}.png")
    frames.append(
        dict(
            i=i,
            stamp=st,
            cam=msg.header.frame_id,
            odom_T_base=look("odom", "base_link", st),
            base_T_cam=look("base_link", msg.header.frame_id, st),
            base_T_arm=look("base_link", "arm_mount", st),
            det=last_obj,
            depth_stamp=dst,
        )
    )
json.dump(dict(K=K, size=size, frames=frames), open(f"{out}/frames.json", "w"))
print(len(frames), "frames")
