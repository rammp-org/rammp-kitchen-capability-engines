"""Show held-out reference JPEGs alongside annotated RAMMS cavity previews."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from prepare import read


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("renders", type=Path)
    cli.add_argument("recording", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--limit", type=int, default=32)
    args = cli.parse_args()
    rows = list(map(json.loads, (args.renders / "manifest.jsonl").read_text().splitlines()))
    rows = rows[: args.limit]
    (far,) = args.recording.glob("*201520*/wrist_camera_color_image_raw_last.jpg")
    reference = [(args.recording / "wrist_closer.jpg", "Real microwave · near"), (far, "Real microwave · far")]
    cells = reference + [(row, f"{row['scene']} · {row['index']} · {row['elevation']:.0f}°") for row in rows]
    width, height = 236, 172
    canvas = Image.new("RGB", (width * 4, height * ((len(cells) + 3) // 4)), "#161b25")
    draw = ImageDraw.Draw(canvas)
    for i, (item, title) in enumerate(cells):
        if isinstance(item, Path):
            bgr = read(item)
        else:
            name = f"{item['index']:06}"
            bgr = read(args.renders / (name + "_rgb.png"))
            seg = read(args.renders / (name + "_mask.png"))
            for channel, color in ((2, (70, 90, 255)), (1, (40, 255, 30))):
                mask = (seg[:, :, channel] > 120) & (np.max(np.delete(seg, channel, axis=2), axis=2) < 50)
                contour, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(bgr, contour, -1, color, 2)
            bgr = np.rot90(bgr, item["quarter_turn"])
        tile = ImageOps.contain(Image.fromarray(bgr[:, :, ::-1]), (width - 8, height - 22))
        x, y = i % 4 * width, i // 4 * height
        canvas.paste(tile, (x + (width - tile.width) // 2, y + 2))
        draw.text((x + 7, y + height - 19), title, fill="white")
    canvas.save(args.output, quality=94)


if __name__ == "__main__":
    main()
