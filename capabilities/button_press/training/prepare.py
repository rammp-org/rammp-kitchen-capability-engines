"""Turn rendered frames into a YOLO pose dataset: labels from the renderer, the camera's look.

    uv run python prepare.py RENDER_DIR [RENDER_DIR ...] OUT_DIR [--edge edge.png]
    uv run python prepare.py --edge-from REAL_FRAMES_DIR edge.png     # once, from the real frames

Label: one object `button_block` with five keypoints in dome_pattern.NAMES order. A keypoint is
the button's centre on the panel (manifest.jsonl, the capture's own pinhole); it is visible (2)
when at least VISIBLE of its dome's pixels show in the class picture, hidden (1) when it is in
the frame but covered, absent (0) outside the frame. A frame is labelled when at least three
centres are in the frame and two visible; anything less is a background image.

The picture is given the wrist camera's look, since the renderer's is clean: exposure, gamma and
white balance, blur, the ISP's sharpening halos, sensor noise, the dark soft border of the
rectified image (edge.png: the border the real frames share) and JPEG.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 640, 400
FX = 398.4
MASKS = np.array([(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 255, 0)])  # BGR of the five domes
VISIBLE = 0.35
MIN_CONTRAST = 6.0  # grey levels (standard deviation) inside the block's box, as rendered
BOX_PAD = 0.6  # x the top-row pitch round the centres, as in label-real.py
EDGE = None


def edge_from(frames, out):
    """The border every real frame shares: where a pixel never lights up in any frame."""
    top = None
    for path in sorted(Path(frames).glob("*/*_rgb.png")):
        gray = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2GRAY)
        top = gray if top is None else np.maximum(top, gray)
    mask = cv2.GaussianBlur(np.clip(top.astype(np.float32) / 60.0, 0, 1), (0, 0), 1.0)
    cv2.imwrite(out, (mask * 255).astype(np.uint8))


def camera_look(img, rng):
    x = img.astype(np.float32) / 255.0
    x = (
        x
        * rng.uniform(0.75, 1.3)
        * np.array([rng.uniform(0.9, 1.06), rng.uniform(0.95, 1.05), rng.uniform(0.94, 1.14)])
    )
    x = np.clip(x, 0, 1) ** rng.uniform(0.8, 1.25)
    if rng.random() < 0.7:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 0.9))
    amount = rng.uniform(0.0, 3.0) if rng.random() < 0.85 else 0.0  # the real frames are heavily sharpened
    if amount:
        x = x + amount * (x - cv2.GaussianBlur(x, (0, 0), rng.uniform(0.8, 1.8)))
    x = x + rng.normal(0, rng.uniform(0.0, 0.018), x.shape) + rng.normal(0, rng.uniform(0.0, 0.01), (*x.shape[:2], 1))
    if EDGE is not None and rng.random() < 0.8:
        shift = np.float32([[1, 0, rng.uniform(-3, 3)], [0, 1, rng.uniform(-3, 3)]])
        x = x * cv2.warpAffine(EDGE, shift, (WIDTH, HEIGHT), borderValue=0.0)[:, :, None]
    out = (np.clip(x, 0, 1) * 255).astype(np.uint8)
    ok, data = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 96))])
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def label(row, mask):
    """(YOLO pose line or '', per-button [u, v, visibility], centroid error of the visible domes)."""
    points = row["keypoints"]
    if not points or any(p is None for p in points):
        return "", [], []
    keys, errors = [], []
    for i, (u, v, z) in enumerate(points):
        inside = 0 <= u < WIDTH and 0 <= v < HEIGHT
        radius = row["radius"] * FX / z
        dome = np.all(mask == MASKS[i], axis=2)
        seen = float(dome.sum()) / max(
            1.0, np.pi * radius * radius * np.cos(np.radians(row["azimuth"])) * np.cos(np.radians(row["elevation"]))
        )
        keys.append([u, v, (2 if seen >= VISIBLE else 1) if inside else 0])
        if seen > 0.9 and radius > 4:  # audit: the class picture's blob sits on the projected centre
            ys, xs = np.nonzero(dome)
            errors.append(float(np.hypot(xs.mean() - u, ys.mean() - v)))
    if sum(k[2] > 0 for k in keys) < 3 or sum(k[2] == 2 for k in keys) < 2:
        return "", keys, errors
    p = np.array([k[:2] for k in keys])
    pitch = np.linalg.norm(p[2] - p[0]) / 2
    lo = np.clip(p.min(0) - BOX_PAD * pitch, 0, [WIDTH - 1, HEIGHT - 1])
    hi = np.clip(p.max(0) + BOX_PAD * pitch, 0, [WIDTH - 1, HEIGHT - 1])
    box = [
        (lo[0] + hi[0] + 1) / 2 / WIDTH,
        (lo[1] + hi[1] + 1) / 2 / HEIGHT,
        (hi[0] - lo[0]) / WIDTH,
        (hi[1] - lo[1]) / HEIGHT,
    ]
    flat = []
    for u, v, s in keys:  # pixel centres are at integers: +0.5 to the image's continuous coordinates
        flat += [(u + 0.5) / WIDTH, (v + 0.5) / HEIGHT, s] if s else [0.0, 0.0, 0]
    return "0 " + " ".join(f"{value:.6f}" for value in box + flat), keys, errors


def one(job):
    folder, out, row = job
    name = f"{row['index']:06d}"
    img = cv2.imread(str(folder / f"{name}_rgb.png"))
    mask = cv2.imread(str(folder / f"{name}_mask.png"))
    if img is None or mask is None:
        return None
    mask = (mask > 127).astype(np.uint8) * 255
    line, keys, errors = label(row, mask)
    contrast = None
    if line:  # a block nobody could see (unlit, or the camera inside something) teaches nothing: leave the frame out
        box = [float(value) for value in line.split()[1:5]]
        x0, x1 = int((box[0] - box[2] / 2) * WIDTH), int((box[0] + box[2] / 2) * WIDTH) + 1
        y0, y1 = int((box[1] - box[3] / 2) * HEIGHT), int((box[1] + box[3] / 2) * HEIGHT) + 1
        contrast = float(cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).std())
        if contrast < MIN_CONTRAST:
            return dict(
                index=row["index"],
                kind=row["kind"],
                labelled=None,
                keys=keys,
                errors=[],
                range_cm=row["range_cm"],
                contrast=contrast,
            )
    split = "val" if row["index"] % 20 == 0 else "train"
    cv2.imwrite(
        str(out / "images" / split / f"{name}.jpg"),
        camera_look(img, np.random.default_rng(row["index"])),
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )
    (out / "labels" / split / f"{name}.txt").write_text(line + "\n" if line else "")
    return dict(
        index=row["index"],
        kind=row["kind"],
        labelled=bool(line),
        keys=keys,
        errors=errors,
        range_cm=row["range_cm"],
        elevation=row["elevation"],
        azimuth=row["azimuth"],
        roll=row["roll"],
        contrast=contrast,
    )


def main():
    global EDGE
    cli = argparse.ArgumentParser()
    cli.add_argument("paths", nargs="*", help="render folders, then the dataset folder")
    cli.add_argument("--edge")
    cli.add_argument("--edge-from", nargs=2)
    args = cli.parse_args()
    if args.edge_from:
        return edge_from(*args.edge_from)
    if args.edge:
        EDGE = cv2.imread(args.edge, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    *folders, out = map(Path, args.paths)
    jobs = [
        (folder, out, json.loads(line))
        for folder in folders
        for line in (folder / "manifest.jsonl").read_text().splitlines()
    ]
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    with Pool(16) as pool:
        done = [r for r in pool.imap_unordered(one, jobs, chunksize=32) if r]
    (out / "prepared.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sorted(done, key=lambda r: r["index"])))
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nkpt_shape: [5, 3]\nflip_idx: [2, 1, 0, 4, 3]\n"
        "kpt_oks_sigmas: [0.035, 0.035, 0.035, 0.035, 0.035]\nnames:\n  0: button_block\n"
    )
    errors = np.array([e for r in done for e in r["errors"]])
    kinds = {}
    for r in done:
        kinds.setdefault(r["kind"], [0, 0, 0])[2 if r["labelled"] is None else int(r["labelled"])] += 1
    print(f"{len(done)} frames; background / labelled / left out (block too dark) by kind: {kinds}")
    print(
        f"class-picture centroid vs projected centre, {len(errors)} domes: median {np.median(errors):.2f} px, "
        f"95th {np.percentile(errors, 95):.2f} px"
    )


if __name__ == "__main__":
    main()
