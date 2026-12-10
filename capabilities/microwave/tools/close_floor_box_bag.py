#!/usr/bin/env python3
"""The close's floor box (node param `ui_close_line_up`, floor_box.close_target) replayed on the microwave's own open
recordings: what it would have said and shown, frame by frame.

The goal comes from one open run (GOAL_RUN), as the node now saves it at the grasp: the chair's pose in odom when the
hand took the handle (the bag's /tf at the run's first gripper command), and the closed door's front from the run's
placement event (handle_in_base, normal_in_base). The pictures come from another run's bag (REPLAY_RUN, default the
same run): its scene camera colour and camera_info and its /tf (odom -> base_link, the camera). Both runs must share
one odometry session (no base restart between them). usage:

  close_floor_box_bag.py GOAL_RUN OUT [--replay REPLAY_RUN] [--video]   (runs/<stamp>_open, with bag/ and run.json)
    -> OUT/summary.json (the state and offsets per scene frame), with --video OUT/close_floor_box.mp4 and OUT/keys.jpg
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

SCENE = "/scene_camera/color/image_raw"
SCENE_INFO = "/scene_camera/color/camera_info"


def _start_epoch(run_dir):
    start = json.load(open(f"{run_dir}/run.json"))["start"]  # "YYYY-MM-DD HH:MM:SS", UTC
    import calendar

    return calendar.timegm(time.strptime(start, "%Y-%m-%d %H:%M:%S"))


def _grasp(run_dir):
    """(epoch s of the grasp: the run's first gripper command, its placement event) of an open run."""
    events = json.load(open(f"{run_dir}/run.json"))["events"]
    grip = next((e for e in events if e["kind"] == "gripper"), None)
    placement = next((e for e in events if e["kind"] == "placement"), None)
    if grip is None or placement is None or placement.get("handle_in_base") is None:
        sys.exit(f"{run_dir}: no grasp or placement in its run.json (a run that stopped before the grasp?)")
    return _start_epoch(run_dir) + float(grip["t"]), placement


class Bag:
    """One run's bag: its /tf in a buffer, then its scene frames in order."""

    def __init__(self, run_dir, topics):
        import rosbag2_py
        import tf2_ros
        from rclpy.duration import Duration

        self.reader = rosbag2_py.SequentialReader()
        self.reader.open(
            rosbag2_py.StorageOptions(uri=f"{run_dir}/bag", storage_id="sqlite3"),
            rosbag2_py.ConverterOptions("cdr", "cdr"),
        )
        self.types = {t.name: t.type for t in self.reader.get_all_topics_and_types()}
        self.reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in topics if t in self.types]))
        self.buf = tf2_ros.Buffer(cache_time=Duration(seconds=3600))

    def messages(self):
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message

        while self.reader.has_next():
            topic, data, _t = self.reader.read_next()
            msg = deserialize_message(data, get_message(self.types[topic]))
            if topic in ("/tf", "/tf_static"):
                for tr in msg.transforms:
                    (self.buf.set_transform_static if topic == "/tf_static" else self.buf.set_transform)(tr, "bag")
                continue
            yield topic, msg

    def tf(self, target, source, t=None):
        from rclpy.time import Time
        from scipy.spatial.transform import Rotation

        for at in ((Time(nanoseconds=int(t * 1e9)) if t is not None else Time()), Time()):
            try:
                tr = self.buf.lookup_transform(target, source, at).transform
            except Exception:  # noqa: BLE001 -- tf2's exceptions: none at that time, the newest then
                continue
            T = np.eye(4)
            q = tr.rotation
            T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            T[:3, 3] = [tr.translation.x, tr.translation.y, tr.translation.z]
            return T
        return None


def _pose(T):
    from ramms_ui_tools.parking import Pose2D

    return None if T is None else Pose2D(float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))


def goal_door(run_dir):
    """The door file the node would have written in this open: the closed front (arm_mount) and floor_box.CHAIR_KEY."""
    from microwave import floor_box as F

    t_grasp, placement = _grasp(run_dir)
    bag = Bag(run_dir, ["/tf", "/tf_static"])
    for _ in bag.messages():
        pass
    chair = _pose(bag.tf("odom", "base_link", t_grasp))
    T_base_arm = bag.tf("base_link", "arm_mount")
    if chair is None or T_base_arm is None:
        sys.exit(f"{run_dir}: no odom -> base_link or base_link -> arm_mount in its bag")
    T_arm_base = np.linalg.inv(T_base_arm)
    h = T_arm_base[:3, :3] @ np.asarray(placement["handle_in_base"], float) + T_arm_base[:3, 3]
    n = T_arm_base[:3, :3] @ np.asarray(placement["normal_in_base"], float)
    door = {"closed_handle": h.tolist(), "closed_normal": n.tolist(), F.CHAIR_KEY: [chair.x, chair.y, chair.yaw]}
    return door, T_base_arm


def main():
    from ramms_ui_tools.lineup import box_sentence, box_zone, floorbox_overlay
    from ramms_ui_tools.parking import PARKED

    from microwave import floor_box as F
    from microwave import line_up as L

    ap = argparse.ArgumentParser()
    ap.add_argument("goal_run")
    ap.add_argument("out")
    ap.add_argument("--replay", default=None)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--along", type=float, default=0.03)  # the node's line_up_* defaults
    ap.add_argument("--across", type=float, default=0.08)
    ap.add_argument("--yaw", type=float, default=6.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tol = L.Tolerance(a.along, a.across, a.yaw)
    door, T_base_arm = goal_door(a.goal_run)
    target = F.close_target(door, T_base_arm, L.start_front().door_span()[1], tol)
    clock = {"t": 0.0}
    target.clock = lambda: clock["t"]
    bag = Bag(a.replay or a.goal_run, ["/tf", "/tf_static", SCENE, SCENE_INFO])
    K, rows, frames, writer, renderer = None, [], [], None, None
    if a.video:
        import cv2
        from ramms_ui_tools.process import InProcessRenderer

        renderer = InProcessRenderer()
    for topic, msg in bag.messages():
        if topic == SCENE_INFO:
            K = np.asarray(msg.k, float).reshape(3, 3)
            continue
        st = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        clock["t"] = st
        p = target.update(_pose(bag.tf("odom", "base_link", st)))
        text, _key = box_sentence(p, "microwave", F.BUTTON_CLOSE, F.BUTTON_CLOSE_ANYWAY)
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
            zone = None
            T_W_cam = bag.tf("odom", msg.header.frame_id, st)
            if K is not None and T_W_cam is not None:
                zone = box_zone(target.box, np.linalg.inv(T_W_cam), K)
            ov = floorbox_overlay(p, F.zone_for(zone, p), appliance="microwave", button=F.BUTTON_CLOSE)
            img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)
            img = img[..., ::-1].copy() if msg.encoding.lower().startswith("rgb") else img.copy()
            out = renderer.render(img, ov, bgr=True, aspect=1.0, height=720)
            if writer is None:
                writer = cv2.VideoWriter(
                    f"{a.out}/close_floor_box.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 4, (out.shape[1], out.shape[0])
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
        goal_run=a.goal_run,
        replay_run=a.replay or a.goal_run,
        chair_at_grasp=door[F.CHAIR_KEY],
        frames=len(rows),
        parked_frames=sum(s == str(PARKED) for s in states),
        first=rows[0] if rows else None,
        last=rows[-1] if rows else None,
        rows=rows,
    )
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
    sys.stdout.write(json.dumps({k: v for k, v in summary.items() if k != "rows"}) + "\n")


if __name__ == "__main__":
    sys.exit(main())
