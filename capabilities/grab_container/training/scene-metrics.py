"""Evaluate standard YOLO segmentation mAP on fixed scene/elevation subsets."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ultralytics import YOLO
from ultralytics.utils import LOGGER


def elevation(row):
    val = row["elevation"]
    if val < 15:
        return "<15"
    if val < 30:
        return "15-30"
    if val < 45:
        return "30-45"
    return "45+"


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("weights", nargs="+", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    LOGGER.disabled = True
    rows = [json.loads(line) for line in (args.data / "manifest.jsonl").read_text().splitlines()]
    groups = {}
    for row in rows:
        if row["split"] != "valid":
            continue
        for key in [("all", "all"), (row.get("scene", "table"), "all"), (row.get("scene", "table"), elevation(row))]:
            groups.setdefault(key, []).append(row)
    output = args.output.open("w")
    writer = csv.writer(output)
    writer.writerow(
        [
            "model",
            "scene",
            "elevation",
            "n",
            "brim_labels",
            "lid_labels",
            "mask_map50",
            "mask_map50_95",
            "brim_map50_95",
            "lid_map50_95",
        ]
    )
    with TemporaryDirectory(prefix="brim-v2-eval-") as temp:
        root = Path(temp)
        for idx, ((scene, elev), entries) in enumerate(sorted(groups.items())):
            path = root / f"{idx}.txt"
            labels = [0, 0]
            files = []
            for row in entries:
                stem = f"sim_{row['index']:06d}"
                files.append(str((args.data / "valid" / "images" / f"{stem}.jpg").resolve()))
                for line in (args.data / "valid" / "labels" / f"{stem}.txt").read_text().splitlines():
                    labels[int(line.split()[0])] += 1
            path.write_text("\n".join(files) + "\n")
            cfg = root / f"{idx}.yaml"
            cfg.write_text(f"path: {root}\ntrain: {path.name}\nval: {path.name}\nnames: [grabber, lid]\n")
            for weight in args.weights:
                result = YOLO(weight).val(
                    data=str(cfg),
                    imgsz=640,
                    batch=4,
                    device="cpu",
                    workers=0,
                    verbose=False,
                    plots=False,
                    project=str(root / "metrics"),
                )
                metrics = result.seg
                class_ap = dict(zip(metrics.ap_class_index, metrics.ap, strict=False))
                writer.writerow(
                    [
                        weight.stem,
                        scene,
                        elev,
                        len(entries),
                        *labels,
                        f"{metrics.map50:.4f}",
                        f"{metrics.map:.4f}",
                        *(f"{class_ap[i]:.4f}" if i in class_ap else "" for i in (0, 1)),
                    ]
                )
                output.flush()
    output.close()


if __name__ == "__main__":
    main()
