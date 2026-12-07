"""Compare serialized YOLO contours with the rotated renderer classes."""

import argparse
import json
from pathlib import Path

import numpy as np
from bins import mask_from_label
from prepare import read


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("renders", nargs="+", type=Path)
    args = cli.parse_args()
    rows = {r["index"]: r for r in map(json.loads, (args.data / "manifest.jsonl").read_text().splitlines())}
    scores = {0: [], 1: []}
    skipped = {0: 0, 1: 0}
    for batch in args.renders:
        for image in sorted(batch.glob("*_mask.png")):
            index = int(image.name.split("_")[0])
            entry = rows[index]
            seg = np.rot90(read(image), entry["quarter_turn"])
            labels = args.data / entry["split"] / "labels" / f"sim_{index:06d}.txt"
            masks = mask_from_label(labels, seg.shape[:2])
            for cls, channel in enumerate((2, 1)):
                ref = (seg[:, :, channel] > 120) & (np.max(np.delete(seg, channel, axis=2), axis=2) < 50)
                if cls not in masks:
                    skipped[cls] += ref.any()
                    continue
                pred = masks[cls]
                scores[cls].append(float((ref & pred).sum() / (ref | pred).sum()))
    for cls, values in scores.items():
        print(cls, len(values), np.quantile(values, [0.0, 0.05, 0.5, 0.95]), "tiny masks omitted", skipped[cls])


if __name__ == "__main__":
    main()
