"""Evaluate a YOLO checkpoint on the reserved wrist frames."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def upright(image, metadata):
    """Match Camera.set_upright from the optical frame's pose in arm_mount."""
    x, y, z, w = metadata["wrist"]["arm_mount_T_camera"]["quat_xyzw"]
    right_z = 2 * (x * z - w * y)
    down_z = 2 * (y * z + w * x)
    turns = max(range(4), key=(-down_z, right_z, down_z, -right_z).__getitem__)
    return np.ascontiguousarray(np.rot90(image, turns))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("views", type=Path)
    args = parser.parse_args()
    model = YOLO(args.weights)
    print("view,cutoff,grabber,lid")
    for path in sorted([*args.views.glob("view*/gc_wrist_rot270.jpg"), *args.views.glob("view*/wrist_color.png")]):
        image = cv2.imread(str(path))
        if path.name == "wrist_color.png":
            image = upright(image, json.loads(path.with_name("meta.json").read_text()))
        for cutoff in (0.5, 0.01):
            result = model.predict(image, conf=cutoff, retina_masks=True, verbose=False, device="cpu")[0]
            scores = {}
            for cls, score in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), strict=False):
                name = result.names[int(cls)]
                scores[name] = max(score, scores.get(name, 0))
            print(path.parent.name, cutoff, scores.get("grabber", ""), scores.get("lid", ""), sep=",")


if __name__ == "__main__":
    main()
