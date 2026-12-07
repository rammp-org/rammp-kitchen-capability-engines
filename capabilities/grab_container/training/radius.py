"""Fit the parked RGB-D brim using the capability's geometric checks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

QUARTER = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def optical_rotation(q):
    x, y, z, w = q
    v = np.array([x, y, z])
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return (2 * w * w - 1) * np.eye(3) + 2 * np.outer(v, v) + 2 * w * cross


def upright(image, depth, meta):
    r = optical_rotation(meta["arm_mount_T_camera"]["quat_xyzw"])
    t = np.array(meta["arm_mount_T_camera"]["xyz"])
    fx, _, cx, _, fy, cy, *_ = meta["K"]
    height, width = image.shape[:2]
    turns = max(range(4), key=lambda k: -(r @ np.linalg.matrix_power(QUARTER, k))[2, 1])
    for _ in range(turns):
        fx, fy, cx, cy, width, height = fy, fx, cy, width - 1 - cx, height, width
    return (
        np.ascontiguousarray(np.rot90(image, turns)),
        np.rot90(depth, turns),
        (fx, fy, cx, cy),
        r @ np.linalg.matrix_power(QUARTER, turns),
        t,
        turns,
    )


def fit(mask, depth, k, r, t):
    fx, fy, cx, cy = k
    ys, xs = np.nonzero(mask)
    z = depth[ys, xs]
    keep = (z > 0.2) & (z < 2.0)
    if np.count_nonzero(keep) < 30:
        return {"rejection": "fewer than 30 brim depth pixels"}
    xs, ys, z = xs[keep], ys[keep], z[keep]
    points = np.column_stack(((xs - cx) * z / fx, (ys - cy) * z / fy, z))
    h = np.median((points @ r.T + t)[:, 2])
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    uv = cv2.convexHull(np.vstack(contours))[:, 0].astype(float)
    rays = np.column_stack(((uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy, np.ones(len(uv)))) @ r.T
    if np.any(rays[:, 2] >= 0):
        return {"rejection": "outline above horizon"}
    xy = (t + ((h - t[2]) / rays[:, 2])[:, None] * rays)[:, :2]
    a, b, k = np.linalg.lstsq(np.column_stack((2 * xy, np.ones(len(xy)))), (xy**2).sum(axis=1), rcond=None)[0]
    radius = np.sqrt(k + a * a + b * b)
    rms = np.sqrt(np.mean((np.linalg.norm(xy - [a, b], axis=1) - radius) ** 2))
    return {
        "radius_mm": 1000 * radius,
        "radius_error_mm": 1000 * (radius - 0.0843),
        "rms_mm": 1000 * rms,
        "brim_height_arm_mount_mm": 1000 * h,
        "valid_pixels": len(z),
        "geometry_pass": bool(rms <= 0.004 and abs(radius - 0.0843) <= 0.003),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("weights", type=Path)
    cli.add_argument("parked", type=Path)
    args = cli.parse_args()
    meta = json.loads((args.parked / "meta.json").read_text())["wrist"]
    w, h = meta["size"]
    rgb = np.fromfile(args.parked / "wrist.bgr", dtype=np.uint8).reshape((h, w, 3))
    if meta["color_encoding"] == "rgb8":
        rgb = rgb[:, :, ::-1]
    depth = np.fromfile(args.parked / "depth.u16", dtype="<u2").reshape((h, w)) / 1000
    image, depth, k, r, t, turns = upright(rgb, depth, meta)
    model = YOLO(args.weights)
    rows = []
    for confidence in (0.5, 0.01):
        pred = model.predict(image, conf=confidence, retina_masks=True, verbose=False, device="cpu")[0]
        row = {"cutoff": confidence}
        for cls, name in pred.names.items():
            ids = [i for i, value in enumerate(pred.boxes.cls.tolist()) if value == cls]
            if ids and pred.masks is not None:
                best = max(ids, key=lambda i: float(pred.boxes.conf[i]))
                row[name] = float(pred.boxes.conf[best])
                if name == "grabber":
                    row["circle"] = fit(pred.masks.data[best].cpu().numpy() > 0.5, depth, k, r, t)
        rows.append(row)
    print(json.dumps({"quarter_turns": turns, "results": rows}, indent=2))


if __name__ == "__main__":
    main()
