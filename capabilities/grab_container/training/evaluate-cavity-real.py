"""Score the two held-out microwave JPEGs and the visibly occupied bag runs."""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from radius import fit, upright
from ultralytics import YOLO


def views(root, bags):
    (far,) = root.glob("*201520*/wrist_camera_color_image_raw_last.jpg")
    for tag, path in (("closer", root / "wrist_closer.jpg"), ("farther", far)):
        yield tag, cv2.imread(str(path)), None
    for run in ("5d624906", "f85ef3c9"):
        for directory in sorted((bags / run).glob("*/")):
            meta = json.loads((directory / "meta.json").read_text())["wrist"]
            w, h = meta["size"]
            raw = np.fromfile(directory / "wrist.bgr", dtype=np.uint8).reshape(h, w, 3)
            if meta["color_encoding"] == "rgb8":
                raw = raw[:, :, ::-1].copy()
            geometry = None
            dep = directory / "depth.u16"
            if dep.exists() and "arm_mount_T_camera" in meta and meta["color_depth_difference_ms"] <= 100:
                depth = np.fromfile(dep, dtype="<u2").reshape(h, w) / 1000
                raw, depth, k, r, t, _ = upright(raw, depth, meta)
                geometry = (depth, k, r, t)
            yield f"{run}/{directory.name}", raw, geometry


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("recording", type=Path)
    cli.add_argument("bags", type=Path)
    cli.add_argument("weights", nargs="+", type=Path)
    args = cli.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "model",
            "view",
            "brim",
            "lid",
            "depth_valid",
            "radius_mm",
            "radius_error_mm",
            "rms_mm",
            "geometry_pass",
            "operational_pass",
            "rejection",
        ]
    )
    frames = list(views(args.recording, args.bags))
    for weights in args.weights:
        model = YOLO(weights)
        for view, image, geometry in frames:
            result = model.predict(image, conf=0.01, retina_masks=True, device="cpu", verbose=False)[0]
            classes = {}
            for i, c in enumerate(result.boxes.cls.tolist()):
                name = result.names[int(c)]
                score = float(result.boxes.conf[i])
                if name not in classes or score > classes[name][0]:
                    classes[name] = score, i
            brim = classes.get("grabber", ("", None))
            lid = classes.get("lid", ("", None))
            circle = {}
            if geometry and brim[1] is not None and result.masks is not None:
                circle = fit(result.masks.data[brim[1]].cpu().numpy() > 0.5, *geometry)
            writer.writerow(
                [
                    weights.stem,
                    view,
                    brim[0],
                    lid[0],
                    bool(geometry),
                    *(circle.get(k, "") for k in ("radius_mm", "radius_error_mm", "rms_mm", "geometry_pass")),
                    bool(brim[0] and brim[0] >= 0.5 and circle.get("geometry_pass")),
                    circle.get("rejection", ""),
                ]
            )


if __name__ == "__main__":
    main()
