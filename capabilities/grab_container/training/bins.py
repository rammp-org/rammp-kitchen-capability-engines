"""Measure brim and lid detection by known synthetic scene factors."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def mask_from_label(path, shape):
    result = {}
    for line in path.read_text().splitlines():
        cls, *pts = map(float, line.split())
        coords = np.array(pts).reshape(-1, 2)
        coords = np.rint(coords * [shape[1], shape[0]]).astype(np.int32)
        target = np.zeros(shape, dtype=np.uint8)
        cv2.fillPoly(target, [coords], 1)
        result[int(cls)] = target.astype(bool)
    return result


def groups(row):
    yield "all", "all"
    yield "view", "core" if row["core"] else "wide"
    yield "elevation", str(np.digitize(row["elevation"], [35, 65]))
    yield "distance", str(np.digitize(row["distance"], [0.33, 0.50]))
    yield "clutter", str(np.digitize(row["clutter"], [5, 15]))
    yield "exposure", row["brightness"]
    yield "luma", str(np.digitize(row["median_luma"], [60, 175]))
    yield "temperature", str(np.digitize(row["temperature"], [3700, 5400]))
    yield "lighting", row["lighting"]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("weights", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    rows = [json.loads(line) for line in (args.data / "manifest.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row["split"] == "valid"]
    model = YOLO(args.weights)
    totals = defaultdict(lambda: np.zeros(7))
    for row in rows:
        stem = f"sim_{row['index']:06d}"
        image = cv2.imread(str(args.data / "valid" / "images" / (stem + ".jpg")))
        labels = mask_from_label(args.data / "valid" / "labels" / (stem + ".txt"), image.shape[:2])
        result = model.predict(image, verbose=False, conf=0.5, retina_masks=True, device=args.device)[0]
        for cls in (0, 1):
            ids = np.flatnonzero(result.boxes.cls.cpu().numpy() == cls)
            scores = result.boxes.conf.cpu().numpy()
            if len(ids):
                best = ids[np.argmax(scores[ids])]
                pred = result.masks.data[best].cpu().numpy().astype(bool)
            else:
                pred = np.zeros(image.shape[:2], dtype=bool)
            gt = labels.get(cls, np.zeros(image.shape[:2], dtype=bool))
            expected, seen = gt.any(), pred.any()
            union = (gt | pred).sum()
            iou = (gt & pred).sum() / union if union else 0
            for factor, group in groups(row):
                totals[factor, group, cls] += [
                    1,
                    expected,
                    seen,
                    expected and seen and iou >= 0.5,
                    len(ids) - int(expected and seen and iou >= 0.5),
                    expected * iou,
                    expected and not seen,
                ]
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "factor",
            "bin",
            "class",
            "frames",
            "positives",
            "frames_predicted",
            "mask_tp50",
            "false_positives",
            "mean_iou_over_positives",
            "positive_misses",
        ]
    )
    for key, value in sorted(totals.items()):
        n, pos, seen, tp, fp, sum_iou, missing = value
        writer.writerow(
            [*key, int(n), int(pos), int(seen), int(tp), int(fp), f"{sum_iou/pos:.4f}" if pos else "", int(missing)]
        )


if __name__ == "__main__":
    main()
