"""Contact sheet of rendered frames with the manifest's button centres drawn on every other tile.

uv run python sheet.py RENDER_DIR OUT.jpg [count] [seed]
"""

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np


def main():
    folder, out = Path(sys.argv[1]), sys.argv[2]
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    rows = [json.loads(line) for line in (folder / "manifest.jsonl").read_text().splitlines()]
    random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 0).shuffle(rows)
    tiles = []
    for row in sorted(rows[:count], key=lambda r: r["index"]):
        img = cv2.imread(str(folder / f"{row['index']:06d}_rgb.png"))
        marked = img.copy()
        for i, p in enumerate(row["keypoints"] or []):
            if p is not None:
                cv2.circle(marked, (round(p[0]), round(p[1])), 3, (0, 255, 0) if i < 3 else (0, 200, 255), 1)
        note = f"{row['index']} {row['kind']} {row['range_cm']:.0f}cm roll {row['roll']:.0f}"
        cv2.putText(marked, note, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        tiles.append(np.hstack([img, marked]))
    cols = 2
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
