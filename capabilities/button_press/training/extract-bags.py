"""Wrist colour, aligned depth and camera pose for every wrist frame of the button_press run bags.

    uv run python extract-bags.py RUNS_DIR OUT_DIR

Writes OUT_DIR/<run>/<stamp_ms>_rgb.png, _depth.png (16-bit mm) and frames.jsonl: per frame the
camera's pose in arm_mount (4x4, optical frame, from /tf at the image stamp), the largest joint
speed around the stamp (rad/s; the arm is still below ~0.01) and the intrinsics. Reads the
sqlite3 bags with `rosbags`, so it needs no ROS installation.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

COLOUR = "/wrist_camera/color/image_raw"
DEPTH = "/wrist_camera/depth/image_rect_raw"
INFO = "/wrist_camera/color/camera_info"
FIXED, CAMERA = "arm_mount", "wrist_camera_color_optical_frame"


def stamp(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def matrix(tr):
    q, t = tr.rotation, tr.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = [t.x, t.y, t.z]
    return m


def nearest(samples, t):
    """The sample nearest in time to t, and how far off it is."""
    i = int(np.argmin([abs(s[0] - t) for s in samples]))
    return samples[i][1], samples[i][0] - t


def camera_pose(edges, t):
    """arm_mount <- camera at time t, walking the tf tree up from the camera."""
    pose, frame, worst = np.eye(4), CAMERA, 0.0
    while frame != FIXED:
        parent, samples = edges[frame]
        m, dt = nearest(samples, t) if len(samples) > 1 else (samples[0][1], 0.0)
        pose, frame, worst = m @ pose, parent, max(worst, abs(dt))
    return pose, worst


def extract(run, out):
    out.mkdir(parents=True, exist_ok=True)
    edges, images, depths, joints, k = {}, [], [], [], None
    topics = (COLOUR, DEPTH, INFO, "/tf", "/tf_static", "/joint_states")
    with AnyReader([run / "bag"], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as reader:
        for c, _, raw in reader.messages([c for c in reader.connections if c.topic in topics]):
            m = reader.deserialize(raw, c.msgtype)
            if c.topic.startswith("/tf"):
                for tr in m.transforms:
                    edges.setdefault(tr.child_frame_id, (tr.header.frame_id, []))[1].append(
                        (stamp(tr.header), matrix(tr.transform))
                    )
            elif c.topic == "/joint_states":
                joints.append((stamp(m.header), np.array(m.position[:7])))
            elif c.topic == INFO:
                k = [m.k[0], m.k[4], m.k[2], m.k[5]]
            elif c.topic == COLOUR:
                img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
                images.append((stamp(m.header), img[:, :, ::-1] if m.encoding == "rgb8" else img))
            else:
                depths.append((stamp(m.header), np.frombuffer(m.data, np.uint16).reshape(m.height, m.width)))
    with (out / "frames.jsonl").open("w") as rows:
        for t, img in images:
            depth, depth_dt = nearest(depths, t)
            pose, tf_dt = camera_pose(edges, t)
            near = [(s, q) for s, q in joints if abs(s - t) < 0.6]
            speed = max(
                (float(np.abs(b[1] - a[1]).max() / (b[0] - a[0])) for a, b in zip(near, near[1:], strict=False)),
                default=-1.0,
            )
            name = f"{round(t * 1000)}"
            cv2.imwrite(str(out / f"{name}_rgb.png"), img)
            cv2.imwrite(str(out / f"{name}_depth.png"), depth)
            row = dict(
                run=run.name,
                frame=name,
                t=t,
                k=k,
                pose=pose.tolist(),
                joint_speed=speed,
                tf_dt=tf_dt,
                depth_dt=depth_dt,
            )
            print(json.dumps(row), file=rows)
    print(run.name, len(images), "frames")


def main():
    runs, out = Path(sys.argv[1]), Path(sys.argv[2])
    for run in sorted(runs.glob("press_*")):
        if (run / "bag" / "metadata.yaml").exists():
            extract(run, out / run.name)


if __name__ == "__main__":
    main()
