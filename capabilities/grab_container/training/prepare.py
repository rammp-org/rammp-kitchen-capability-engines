"""Build versioned YOLO data from aligned Unreal RGB and visible class passes."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def bridge(outer, inner):
    # A doubled seam encodes a hole or disconnected component in one YOLO polygon.
    distances = ((outer[:, None, :] - inner[None, :, :]) ** 2).sum(axis=2)
    first, second = np.unravel_index(np.argmin(distances), distances.shape)
    joined = np.roll(inner, -second, axis=0)
    return np.concatenate((outer[: first + 1], joined, joined[:1], outer[first:]))


def polygon(mask):
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    parents = hierarchy[0, :, 3]
    rings = []
    for index, parent in enumerate(parents):
        if parent != -1 or cv2.contourArea(contours[index]) < 12:
            continue
        ring = cv2.approxPolyDP(contours[index], 0.65, True).reshape(-1, 2)
        for child in np.flatnonzero(parents == index):
            if cv2.contourArea(contours[child]) >= 12:
                hole = cv2.approxPolyDP(contours[child], 0.65, True).reshape(-1, 2)
                ring = bridge(ring, hole)
        rings.append(ring)
    if not rings:
        return None
    result = rings[0]
    for ring in rings[1:]:
        result = bridge(result, ring)
    return result / np.array([mask.shape[1], mask.shape[0]])


def read(path):
    value = cv2.imread(str(path))
    if value is None:
        raise ValueError(f"Missing or unreadable file {path}")
    return value


def convert(source, entry, images, labels):
    index = entry["index"]
    stem = f"{index:06d}"
    turns = entry["quarter_turn"]
    bgr = np.rot90(read(source / f"{stem}_rgb.png"), turns).copy()
    seg = np.rot90(read(source / f"{stem}_mask.png"), turns)
    rng = np.random.default_rng(40000 + index)
    if rng.random() < 0.55:
        bgr = cv2.GaussianBlur(bgr, (3, 3), rng.uniform(0.25, 1.05))
    gains = rng.uniform(0.9, 1.1, 3) * rng.choice([[1, 1, 1], [1.10, 0.95, 1.09]])
    noise = rng.normal(0, rng.uniform(0.4, 4.8 if entry["brightness"] == "dim" else 2.8), bgr.shape)
    bgr = np.clip(bgr * gains + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(str(images / f"sim_{stem}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(62, 98))])
    lines = []
    for cls, channel in enumerate((2, 1)):
        selected = seg[:, :, channel] > 120
        selected &= np.max(np.delete(seg, channel, axis=2), axis=2) < 50
        coordinates = polygon(selected)
        if coordinates is not None:
            lines.append(str(cls) + " " + " ".join(f"{value:.6f}" for value in coordinates.ravel()))
    (labels / f"sim_{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines), float(np.median(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))


def yaml(path, train, val):
    path.write_text(f"train: {train}\nval: {val}\nnames: [grabber, lid]\n")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("renders", nargs="+", type=Path)
    cli.add_argument("--original", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    entries = []
    for split in ("train", "valid"):
        for category in ("images", "labels"):
            (root / split / category).mkdir(parents=True)
    for source in args.renders:
        for row in (source / "manifest.jsonl").read_text().splitlines():
            entry = json.loads(row)
            split = "valid" if (entry["index"] // 2) % 8 == 7 else "train"
            count, median = convert(source, entry, root / split / "images", root / split / "labels")
            entries.append({**entry, "split": split, "instances": count, "median_luma": median})
    if len({row["index"] for row in entries}) != len(entries):
        raise ValueError("Duplicate render indices")
    (root / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in entries))
    for category in ("images", "labels"):
        shutil.copytree(args.original / "valid" / category, root / "real_valid" / category)
    for category in ("images", "labels"):
        mixed = root / "mixed" / category
        mixed.mkdir(parents=True)
        for path in (root / "train" / category).iterdir():
            (mixed / path.name).symlink_to(path.resolve())
        for path in (args.original / "train" / category).iterdir():
            shutil.copy2(path, mixed / path.name)
    yaml(root / "synthetic.yaml", "train/images", "valid/images")
    yaml(root / "mixed.yaml", "mixed/images", "valid/images")
    yaml(root / "regression.yaml", "train/images", "real_valid/images")
    with (root / "SHA256SUMS").open("w") as output:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(root), file=output)
    print(f"{len(entries)} frames with {sum(x['instances'] for x in entries)} masks")


if __name__ == "__main__":
    main()
