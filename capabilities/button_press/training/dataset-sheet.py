"""Contact sheet of a random sample of the prepared dataset, as the model sees it.

    uv run python dataset-sheet.py DATASET_DIR OUT.jpg [count] [seed]

The block's box in green, its keypoints red where visible and blue where hidden; the frame's
kind and range from prepared.jsonl.
"""

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

COLUMNS = 6


def main():
    root, out = Path(sys.argv[1]), sys.argv[2]
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 48
    rows = [json.loads(line) for line in (root / "prepared.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row["labelled"] is not None]
    random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 0).shuffle(rows)
    tiles = []
    for row in sorted(rows[:count], key=lambda r: r["index"]):
        split = "val" if row["index"] % 20 == 0 else "train"
        img = cv2.imread(str(root / "images" / split / f"{row['index']:06d}.jpg"))
        h, w = img.shape[:2]
        for line in (root / "labels" / split / f"{row['index']:06d}.txt").read_text().splitlines():
            v = [float(value) for value in line.split()]
            lo = (round((v[1] - v[3] / 2) * w), round((v[2] - v[4] / 2) * h))
            hi = (round((v[1] + v[3] / 2) * w), round((v[2] + v[4] / 2) * h))
            cv2.rectangle(img, lo, hi, (0, 255, 0), 1)
            for x, y, seen in zip(v[5::3], v[6::3], v[7::3], strict=True):
                if seen:
                    cv2.circle(
                        img, (round(x * w - 0.5), round(y * h - 0.5)), 2, (0, 0, 255) if seen == 2 else (255, 0, 0), -1
                    )
        note = f"{row['index']} {row['kind']} {row['range_cm']:.0f} cm"
        cv2.putText(img, note, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        tiles.append(img)
    while len(tiles) % COLUMNS:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i : i + COLUMNS]) for i in range(0, len(tiles), COLUMNS)])
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
