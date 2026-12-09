"""Shelf view's feed, offline: the scan animation, an eased pan between items and rows, and the
exit countdown in all four directions, rendered at the feed's rate (24 Hz) on a drawn stand-in for
the wrist image, as PNG frames, an MP4 and (with Pillow) a GIF per sequence. Also times one frame's
draw at 480p and 720p. No ROS.

    uv run --no-project --with numpy --with opencv-python-headless --with pillow python3 \
        capabilities/fridge_peering_mode/tools/ui_preview.py <out dir> [width height [screenshot]]

With a RammpUI screenshot (1080 x 1920, the Robot view panel), one pan frame is also pasted into
its camera panel: in_rammpui.png.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared" / "ramms_ui_tools"))

from fridge_peering_mode import annotate as an  # noqa: E402
from fridge_peering_mode import pan  # noqa: E402

HZ = 24.0
FRAME = {"aspect": 1.0, "height": 720}  # ui_overlay_aspect, ui_overlay_height_px
HINTS = ("< > item", "^ v row", "hold at an end to exit")


def stand_in(w: int, h: int) -> tuple[np.ndarray, dict]:
    """A dim fridge interior: two shelves and five items, and their boxes (rows of xyxy)."""
    img = np.full((h, w, 3), (38, 40, 44), np.uint8)
    s = w / 640.0
    cv2.rectangle(img, (int(60 * s), int(30 * s)), (int(580 * s), int(450 * s)), (70, 74, 80), -1)
    for y in (230, 440):
        cv2.rectangle(
            img, (int(60 * s), int(y * s)), (int(580 * s), int((y + 8) * s)), (150, 150, 150), -1
        )
    rows = {
        0: [
            (110, 120, 200, 228, "food container"),
            (240, 140, 300, 228, "can"),
            (350, 110, 460, 228, "food container"),
        ],
        1: [(150, 330, 230, 438, "cup"), (380, 300, 470, 438, "cup")],
    }
    colours = [(200, 90, 60), (60, 140, 200), (90, 180, 90), (220, 220, 220), (180, 120, 200)]
    boxes, k = {}, 0
    for r, items in rows.items():
        boxes[r] = []
        for x0, y0, x1, y1, cls in items:
            xyxy = tuple(v * s for v in (x0, y0, x1, y1))
            cv2.rectangle(
                img,
                (int(xyxy[0]), int(xyxy[1])),
                (int(xyxy[2]), int(xyxy[3])),
                colours[k % len(colours)],
                -1,
            )
            boxes[r].append((xyxy, cls))
            k += 1
    return img, boxes


def scan_frames(img, seconds=3.0, period=1.5):
    out = []
    for k in range(int(seconds * HZ)):
        t = k / HZ
        ov = an.Overlay(scanning=(t % period) / period, scan_text=an.SCANNING_TEXT)
        out.append(an.render(img, ov, bgr=False, **FRAME))
    return out


def pan_frames(img, boxes, w, h):
    """The selection steps right along the top row, then down a row, one step every 0.6 s, the
    crop eased over 0.25 s (shelf_io.ShelfFeed's CropTween)."""
    steps = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 0)]
    tw = pan.CropTween(0.25, lead=1.0 / HZ)
    out, t = [], 0.0
    for row, sel in steps:
        items = boxes[row]
        xyxys = [b for b, _ in items]
        crop = pan.crop(xyxys, xyxys[sel], w, h, 2.0, 0.05)
        for _ in range(int(0.6 * HZ)):
            ov = an.Overlay(
                boxes=tuple(an.Box(b, c, i == sel) for i, (b, c) in enumerate(items)),
                title=an.row_title(row, 2),
                hints=HINTS,
                crop=tw.at(crop, (0, 0, w, h), "still", t),
            )
            out.append(an.render(img, ov, bgr=False, **FRAME))
            t += 1.0 / HZ
    return out


def countdown_frames(img, boxes, hold_s=1.5):
    items = boxes[1]
    out = []
    for side in ("left", "right", "up", "down"):
        for k in range(int(hold_s * HZ) + 1):
            ov = an.Overlay(
                boxes=tuple(an.Box(b, c, i == 0) for i, (b, c) in enumerate(items)),
                title=an.row_title(1, 2),
                hints=HINTS,
                countdown=an.countdown(side, k / (hold_s * HZ)),
            )
            out.append(an.render(img, ov, bgr=False, **FRAME))
    return out


def write(frames, out: Path, name: str) -> list[Path]:
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        cv2.imwrite(str(d / f"{i:04d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    h, w = frames[0].shape[:2]
    mp4 = out / f"{name}.mp4"
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), HZ, (w, h))
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    made = [d, mp4]
    try:
        from PIL import Image
    except ImportError:
        return made
    gif = out / f"{name}.gif"
    pics = [Image.fromarray(f) for f in frames]
    pics[0].save(gif, save_all=True, append_images=pics[1:], duration=int(1000 / HZ), loop=0)
    return made + [gif]


def timing(w: int, h: int, n: int = 60) -> dict:
    """ms per frame of the heaviest screens at w x h: scan, and navigation with a crop and the
    countdown."""
    img, boxes = stand_in(w, h)
    items = boxes[0]
    xyxys = [b for b, _ in items]
    nav = an.Overlay(
        boxes=tuple(an.Box(b, c, i == 1) for i, (b, c) in enumerate(items)),
        title=an.row_title(0, 2),
        hints=HINTS,
        countdown=an.countdown("right", 0.5),
        crop=pan.crop(xyxys, xyxys[1], w, h, 2.0, 0.05),
    )
    out = {}
    scan = an.Overlay(scanning=0.4, scan_text=an.SCANNING_TEXT)
    for name, ov in (("scan", scan), ("navigate", nav)):
        an.render(img, ov, bgr=True, **FRAME)
        t0 = time.perf_counter()
        for _ in range(n):
            an.render(img, ov, bgr=True, **FRAME)
        out[name] = 1000.0 * (time.perf_counter() - t0) / n
    return out


def in_context(frame: np.ndarray, screenshot: Path, out: Path) -> Path | None:
    """`frame` pasted into the RammpUI screenshot's square camera panel (1080 x 1920 phone
    layout: the image inside the white frame at x 50-1030, y 254-1234), as RammpUI scales it."""
    shot = cv2.imread(str(screenshot))
    if shot is None:
        return None
    x0, y0, side = 50, 254, 980
    if shot.shape[0] < y0 + side or shot.shape[1] < x0 + side:
        return None
    fh, fw = frame.shape[:2]
    s = side / float(max(fh, fw))  # contain, as a square frame in a square panel is either way
    dw, dh = int(round(fw * s)), int(round(fh * s))
    big = cv2.resize(
        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), (dw, dh), interpolation=cv2.INTER_LINEAR
    )
    shot[
        y0 + (side - dh) // 2 : y0 + (side - dh) // 2 + dh,
        x0 + (side - dw) // 2 : x0 + (side - dw) // 2 + dw,
    ] = big
    path = out / "in_rammpui.png"
    cv2.imwrite(str(path), shot)
    return path


def main(argv) -> int:
    out = Path(argv[1])
    w, h = (int(argv[2]), int(argv[3])) if len(argv) > 3 else (640, 360)
    shot = Path(argv[4]) if len(argv) > 4 else None
    out.mkdir(parents=True, exist_ok=True)
    img, boxes = stand_in(w, h)
    made = []
    made += write(scan_frames(img), out, "scan")
    pans = pan_frames(img, boxes, w, h)
    made += write(pans, out, "pan")
    made += write(countdown_frames(img, boxes), out, "countdown")
    if shot is not None:
        p = in_context(pans[len(pans) // 5 + 10], shot, out)
        made += [p] if p else []
    lines = [
        f"source {w}x{h}, frames {an.frame_size(h, w, **FRAME)[::-1]} @ {HZ:g} Hz (budget "
        f"{1000 / HZ:.1f} ms/frame), font {an.font_name()}"
    ]
    for size in ((640, 360), (640, 480), (1280, 720)):
        t = timing(*size)
        lines.append(
            f"source {size[0]}x{size[1]}: " + ", ".join(f"{k} {v:.2f} ms" for k, v in t.items())
        )
    (out / "timing.txt").write_text("\n".join(lines) + "\n")
    sys.stdout.write("\n".join(lines + [str(p) for p in made]) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
