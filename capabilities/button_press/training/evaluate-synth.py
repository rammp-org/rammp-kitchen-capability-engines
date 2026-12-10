"""Score a pose model on the rendered validation split, by how steeply the panel is seen.

    uv run python evaluate-synth.py DATASET_DIR WEIGHTS [--conf 0.5]

For looks no real frame covers yet (the pitched-down press pose). Frames at 20-38 cm with all
five buttons visible, grouped by the camera's elevation above the panel's normal; the error is
each keypoint against the renderer's label, in pixels and in mm on the panel (pixels x range /
fx). Rendered frames flatter the model: read these beside the real numbers, not instead of them.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

FX = 398.4
GROUPS = [(-25, 10), (10, 20), (20, 35), (35, 45), (45, 55)]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("weights")
    cli.add_argument("--conf", type=float, default=0.5)
    args = cli.parse_args()
    model = YOLO(args.weights)
    rows = [json.loads(line) for line in (args.data / "prepared.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["index"] % 20 == 0 and r["labelled"] is not None]  # the validation split
    close, empty, alarms = {group: [] for group in GROUPS}, 0, 0
    for row in rows:
        img = cv2.imread(str(args.data / "images/val" / f"{row['index']:06d}.jpg"))
        result = model.predict(img, imgsz=640, conf=args.conf, device="cpu", verbose=False)[0]
        if not row["labelled"]:
            empty += 1
            alarms += len(result.boxes) > 0
            continue
        truth = np.array(row["keys"])
        if not (truth[:, 2] == 2).all() or not 20 <= row["range_cm"] <= 38:
            continue
        group = next(g for g in GROUPS if g[0] <= row["elevation"] <= g[1])
        if not len(result.boxes):
            close[group].append(None)
            continue
        points = result.keypoints.xy[int(result.boxes.conf.argmax())].numpy() - 0.5
        close[group].append(np.linalg.norm(points - truth[:, :2], axis=1) * row["range_cm"] * 10 / FX)
    print("| elevation deg | frames | found | median mm | 95th mm | worst frame mm |")
    print("| --- | --- | --- | --- | --- | --- |")
    for group, errors in close.items():
        found = np.array([e for e in errors if e is not None])
        if not len(found):
            continue
        print(
            f"| {group[0]} to {group[1]} | {len(errors)} | {len(found)} | {np.median(found):.2f} | "
            f"{np.percentile(found, 95):.2f} | {found.max():.2f} |"
        )
    print(f"\nFrames without a labelled block: {empty}, answers on them: {alarms}.")


if __name__ == "__main__":
    main()
