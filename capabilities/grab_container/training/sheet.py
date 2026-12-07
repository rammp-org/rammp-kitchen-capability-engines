"""Compare today's upright robot frames with RGB and masks from RAMMS."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from prepare import read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("renders", type=Path)
    parser.add_argument("views", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    samples = sorted(args.renders.glob("*_rgb.png"))
    turns = {
        row["index"]: row["quarter_turn"]
        for row in map(json.loads, (args.renders / "manifest.jsonl").read_text().splitlines())
    }
    paths = sorted(args.views.glob("view*/gc_wrist_rot270.jpg"))
    if len(samples) < 4 or len(paths) != 4:
        raise ValueError("Expected four real frames and at least four synthetic frames")
    width, height = 215, 184
    rows = 1 + (len(samples) + 3) // 4
    canvas = Image.new("RGB", (4 * width, rows * height), "#141a24")
    draw = ImageDraw.Draw(canvas)
    for index, path in enumerate(paths + samples):
        image = read(path)
        real = index < len(paths)
        label = f"Robot · {path.parent.name}" if real else f"RAMMS · {path.name[:6]}"
        if not real:
            seg = read(path.with_name(path.name.replace("_rgb", "_mask")))
            for channel, color in [(2, (45, 80, 255)), (1, (55, 235, 55))]:
                values = (seg[:, :, channel] > 120) & (np.max(np.delete(seg, channel, axis=2), axis=2) < 50)
                curves, _ = cv2.findContours(values.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image, curves, -1, color, 1)
            image = np.rot90(image, turns[int(path.name[:6])])
        tile = ImageOps.contain(Image.fromarray(image[:, :, ::-1]), (width - 10, height - 24))
        col, row = index % 4, index // 4
        canvas.paste(tile, (col * width + (width - tile.width) // 2, row * height + 3))
        draw.text((col * width + 6, (row + 1) * height - 20), label, fill="white")
    canvas.save(args.output, quality=94)


if __name__ == "__main__":
    main()
