#!/usr/bin/env python3
"""The fridge line-up's floor_box view (line_up.py's style, floor_box.py) replayed on one of fridge_hook's own run
recordings: what it would have said and shown, frame by frame, at the open's start.

The measurement is the run's own: the handle looks its console logged ("look N: handle [...] door normal [...]", the
open's detector on the wrist, as the line-up runs it), each fed to the line-up's Guide at its time with the chair's
odometry then. The bag gives the rest: /tf and /tf_static (odom -> base_link, the cameras), the scene camera's colour
and camera_info, the wrist camera's camera_info. The box is the line-up's own: #176's reference placement (line_up.REF)
grown by the node's default tolerance. usage:

  floor_box_bag.py RUN_DIR OUT [--video]   (RUN_DIR: runs/<stamp>_open, with bag/, console.log and run.json)
    -> OUT/summary.json (the state and offsets per scene frame), with --video OUT/floor_box.mp4 and OUT/keys.jpg
"""

import argparse
import calendar
import json
import math
import os
import re
import sys
import time

import numpy as np

LOOK = re.compile(
    r"^(\d\d):(\d\d):(\d\d)\s+INFO\s+look \d+: handle \[\s*([-\d.e]+)\s+([-\d.e]+)\s+([-\d.e]+)\s*\].*"
    r"door normal \[\s*([-\d.e]+)\s+([-\d.e]+)"
)


def looks(run_dir):
    """The run's logged handle looks: [(epoch s, detection dict)], their clock the run's start date's (UTC)."""
    start = json.load(open(f"{run_dir}/run.json"))["start"]  # "YYYY-MM-DD HH:MM:SS"
    day = calendar.timegm(time.strptime(start[:10], "%Y-%m-%d"))
    out = []
    for line in open(f"{run_dir}/console.log"):
        m = LOOK.match(line.strip())
        if m:
            hh, mm, ss = (int(v) for v in m.groups()[:3])
            hx, hy, hz, nx, ny = (float(v) for v in m.groups()[3:])
            out.append((day + 3600 * hh + 60 * mm + ss, dict(handle=(hx, hy, hz), normal=(nx, ny, 0.0))))
    return out


def main():
    import rosbag2_py
    import tf2_ros
    from rclpy.duration import Duration
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    from fridge_hook import line_up as lu

    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--along", type=float, default=0.05)
    ap.add_argument("--across", type=float, default=0.08)
    ap.add_argument("--yaw", type=float, default=6.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pending = looks(a.run_dir)
    if not pending:
        sys.exit(f"{a.run_dir}: no handle look in its console.log")
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=f"{a.run_dir}/bag", storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    wanted = {
        "/tf",
        "/tf_static",
        "/scene_camera/color/image_raw",
        "/scene_camera/color/camera_info",
        "/wrist_camera/color/camera_info",
    }
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in wanted if t in types]))
    buf = tf2_ros.Buffer(cache_time=Duration(seconds=3600))

    class Buf:  # line_up.run's tf/odom read a WristCamera's tf_buffer: the bag's here
        tf_buffer = buf

    clock = {"t": 0.0}
    tol = lu.Tolerance(a.along, a.across, a.yaw)
    g = None
    scene = {"K": None, "box": None, "goal": None}
    K_wrist = wrist_frame = wrist_size = None
    rows, frames, writer, renderer = [], [], None, None
    fed, last_look = [], [None]
    first_stamp = None
    if a.video:
        import cv2
        from ramms_ui_tools.process import InProcessRenderer

        renderer = InProcessRenderer()
    from rclpy.time import Time
    from scipy.spatial.transform import Rotation

    def tf(target, source, stamp=None):
        for t in ((Time.from_msg(stamp) if stamp is not None else Time()), Time()):
            try:
                tr = buf.lookup_transform(target, source, t).transform
            except Exception:  # noqa: BLE001 -- tf2's exceptions: none at that stamp, the newest then
                continue
            T = np.eye(4)
            q = tr.rotation
            T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            T[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
            return T
        return None

    def odom(stamp=None):
        T = tf("odom", "base_link", stamp)
        return None if T is None else lu.Pose2D(float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))

    def stamp_of(t):
        from builtin_interfaces.msg import Time as TimeMsg

        return TimeMsg(sec=int(t), nanosec=int((t % 1) * 1e9))

    while reader.has_next():
        topic, data, _t = reader.read_next()
        msg = deserialize_message(data, get_message(types[topic]))
        if topic in ("/tf", "/tf_static"):
            for tr in msg.transforms:
                (buf.set_transform_static if topic == "/tf_static" else buf.set_transform)(tr, "bag")
            continue
        if topic == "/scene_camera/color/camera_info":
            scene["K"] = np.asarray(msg.k, float).reshape(3, 3)
            continue
        if topic == "/wrist_camera/color/camera_info":
            K_wrist, wrist_frame, wrist_size = (
                np.asarray(msg.k, float).reshape(3, 3),
                msg.header.frame_id,
                (msg.width, msg.height),
            )
            continue
        st = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        clock["t"] = st
        first_stamp = st if first_stamp is None else first_stamp
        if g is None and K_wrist is not None:
            T_base_arm, T_arm_cam = tf("base_link", "arm_mount"), tf("arm_mount", wrist_frame)
            if T_base_arm is not None and T_arm_cam is not None:
                g = lu.Guide(
                    lu.Front.from_det(lu.REF),
                    T_base_arm,
                    T_arm_cam,
                    K_wrist,
                    wrist_size,
                    tol,
                    odom,
                    clock=lambda: clock["t"],
                )
        if g is None:
            continue
        while pending and pending[0][0] <= st:  # the looks taken by now, each with the chair's pose then
            t_look, det = pending.pop(0)
            fed.append(t_look)
            last_look[0] = det
            g.measured(lu.Front.from_det(det), odom(stamp_of(t_look)))
        if not pending and last_look[0] is not None and g.tracker.wants_looks and st - fed[-1] >= 1.0:
            # the open logged two looks; the line-up looks about once a second while it waits: its next look of the
            # same still chair is this one again
            fed.append(st)
            g.measured(lu.Front.from_det(last_look[0]), odom(msg.header.stamp))
        g.tracker.watch(odom(), st)
        pose = odom(msg.header.stamp)
        view = g.view()  # the line-up's loop: the words and the state, from the chair's odometry now
        if g.tracker.use_odom and pose is not None:
            view = g.view(at=pose)  # ... and its feed's frame: drawn for the chair where this image was taken
        p = view.parking
        text, _key = lu._box_sentence(p)
        off = p.offset
        rows.append(
            dict(
                t=round(st, 3),
                state=str(p.state),
                ahead_cm=None if off is None else round(100 * off.ahead, 1),
                left_cm=None if off is None else round(100 * off.left, 1),
                yaw_deg=None if off is None else round(math.degrees(off.yaw), 1),
                words=text,
            )
        )
        if renderer is not None:
            img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
            img = img[..., ::-1].copy() if msg.encoding.lower().startswith("rgb") else img.copy()
            ov = lu._box_overlay(p, g.goal_W, tol, scene, msg, pose, tf)
            out = renderer.render(img, ov, bgr=True, aspect=1.0, height=720)
            if writer is None:
                writer = cv2.VideoWriter(
                    f"{a.out}/floor_box.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 4, (out.shape[1], out.shape[0])
                )
            writer.write(out)
            frames.append(out)
    if writer is not None:
        writer.release()
        pick = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(6, len(frames)))]
        small = [cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2)) for f in pick]
        while len(small) % 3:
            small.append(np.zeros_like(small[0]))
        cv2.imwrite(
            f"{a.out}/keys.jpg",
            np.vstack([np.hstack(small[i : i + 3]) for i in range(0, len(small), 3)]),
            [cv2.IMWRITE_JPEG_QUALITY, 85],
        )
    states = [r["state"] for r in rows]
    summary = dict(
        run=a.run_dir,
        frames=len(rows),
        looks_logged=len(looks(a.run_dir)),
        looks_fed=len(fed),
        first_look_after_s=None if first_stamp is None else round(looks(a.run_dir)[0][0] - first_stamp, 1),
        parked_frames=sum(s == str(lu.PARKED) for s in states),
        last=rows[-1] if rows else None,
        rows=rows,
    )
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
    sys.stdout.write(json.dumps({k: v for k, v in summary.items() if k != "rows"}) + "\n")


if __name__ == "__main__":
    sys.exit(main())
