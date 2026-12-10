"""The table line-up guide replayed on a recorded drive: scene-camera frames, odometry and odom3d's objects as
extracted from a rosbag2 (frames.json + f_*.jpg: the PR's tools/extract_frames.py), through the guide's own code,
with the bag's clock. Writes OUT/line_up.mp4 and OUT/stills.jpg (a few states side by side).

    python3 tools/render_bag.py FRAMES_DIR OUT --task grab|place [--spot X Y] [--style floor_box|ghost_top]
    (--spot: the place spot, odom m; --style: the picture, as the engines' ui_line_up_style)
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ramms_ui_tools.parking import Pose2D  # noqa: E402
from ramms_ui_tools.render import render  # noqa: E402

from table_line_up import floor_box as FB  # noqa: E402
from table_line_up import guide as G  # noqa: E402


def pose2d(T):
    T = np.asarray(T, float)
    return Pose2D(float(T[0, 3]), float(T[1, 3]), float(np.arctan2(T[1, 0], T[0, 0])))


def main():
    ap = argparse.ArgumentParser()
    (
        ap.add_argument("frames"),
        ap.add_argument("out"),
        ap.add_argument("--task", choices=("grab", "place"), default="grab"),
    )
    ap.add_argument("--spot", type=float, nargs=2, help="the place spot in odom (x y), m")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--style", choices=("floor_box", "ghost_top"), default="floor_box")
    a = ap.parse_args()
    F = json.load(open(f"{a.frames}/frames.json"))
    frames = [f for f in F["frames"] if f["odom_T_base"] and f["base_T_cam"] and f["base_T_arm"]]
    task = G.GRAB if a.task == "grab" else G.PLACE
    clock = {"t": frames[0]["stamp"]}
    odom_now = {"P": None}
    g = G.Guide(
        task,
        frames[0]["base_T_arm"],
        frames[0]["base_T_cam"],
        np.asarray(F["K"]),
        F["size"],
        odom=lambda: odom_now["P"],
        clock=lambda: clock["t"],
    )
    stamps = np.array([f["stamp"] for f in frames])
    boxes = FB.Boxes(g.tolerance, G.FOOTPRINT)

    def odom_at(t):  # the chair's odom pose at t, between the extracted frames
        i = int(np.clip(np.searchsorted(stamps, t), 1, len(frames) - 1))
        a0, a1 = pose2d(frames[i - 1]["odom_T_base"]), pose2d(frames[i]["odom_T_base"])
        u = float(np.clip((t - stamps[i - 1]) / max(stamps[i] - stamps[i - 1], 1e-6), 0, 1))
        dyaw = np.arctan2(np.sin(a1.yaw - a0.yaw), np.cos(a1.yaw - a0.yaw))
        return Pose2D(a0.x + u * (a1.x - a0.x), a0.y + u * (a1.y - a0.y), a0.yaw + u * dyaw)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vw, last_det, states, rows = None, None, [], []
    for f in frames:
        clock["t"] = f["stamp"]
        odom_now["P"] = pose2d(f["odom_T_base"])
        g.watch(odom_now["P"], clock["t"])
        d = f["det"]
        if d and d["stamp"] != last_det and d["base_T_frame"] and (g.use_odom is None or g.wants_looks):
            last_det = d["stamp"]
            P = odom_at(d["stamp"])
            dpath = Path(a.frames) / f"d_{f['i']:04d}.png"
            depth = None
            if dpath.exists():
                depth = (cv2.imread(str(dpath), -1) / 1000.0, np.asarray(F["K"]), f["base_T_cam"])
            look = G.look_from(d["objects"], d["base_T_frame"], task, depth=depth)
            if look is not None and task is G.PLACE and a.spot:
                it = P.inverse().points([a.spot])[0]
                look = G.Look(look.face, look.top_z, (float(it[0]), float(it[1]), look.top_z))
            g.measured(look, P)
        view = g.view()
        img = cv2.imread(f"{a.frames}/f_{f['i']:04d}.jpg")
        if a.style == "floor_box":  # the box seen from the camera where this frame was taken
            T_odom_cam = np.asarray(f["odom_T_base"], float) @ np.asarray(f["base_T_cam"], float)
            box = boxes.box(getattr(g, "goal_W", None))
            ov = FB.overlay(
                view.parking, box, odom_now["P"], np.linalg.inv(T_odom_cam), np.asarray(F["K"]), task.button
            )
        else:
            ov = G.overlay(view, task)
        frame = render(img, ov, bgr=True, aspect=1.0, height=720)
        if vw is None:
            vw = cv2.VideoWriter(str(out / "line_up.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, frame.shape[1::-1])
        vw.write(frame)
        p = view.parking
        off = p.offset
        rows.append(
            dict(
                t=round(f["stamp"] - frames[0]["stamp"], 2),
                state=p.state,
                words=(FB.sentence(p, task.button, task.anyway) if a.style == "floor_box" else G.sentence(p, task))[0],
                off=None
                if off is None
                else [
                    round(off.ahead, 3),
                    round(off.left, 3),
                    round(float(np.degrees(off.yaw)), 1),
                ],
            )
        )
        if not states or states[-1][0] != p.state or f is frames[-1]:
            states.append((p.state, frame.copy(), rows[-1]["t"]))
    vw.release()
    json.dump(rows, open(out / "line_up.json", "w"), indent=0)
    # stills: up to 4 states, evenly from the distinct ones
    pick = [states[int(round(k))] for k in np.linspace(0, len(states) - 1, min(4, len(states)))]
    tiles = []
    for s, im, t in pick:
        im = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2))
        cv2.putText(
            im,
            f"t={t:.0f}s {s}",
            (10, im.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        tiles.append(im)
    cv2.imwrite(str(out / "stills.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(frames)} frames -> {out}/line_up.mp4; states {[s for s, _, _ in states]}")


if __name__ == "__main__":
    main()
