"""Score a button-block pose model on the real wrist frames, beside dome_pattern.detect.

    uv run python evaluate.py REAL_DIR OUT_DIR [--weights best.pt] [--conf 0.5]

REAL_DIR holds frames/<run>/<stamp>_rgb.png, _depth.png and labels/labels.jsonl (label-real.py).
Three detectors on the same frames, CPU only:

  stock      dome_pattern.detect: ring search, layout fit, rim shift
  model      the pose model's five keypoints, top box above --conf
  model+rim  the same keypoints moved by dome_pattern's rim shift (its stage 3) on the depth plane

A frame's answer is right when every labelled button is within TOLERANCE of the top-row pitch
(5 mm) of its label, near when within NEAR (10 mm: the right buttons, coarsely); otherwise it is
a wrong fit, and "handle" when it sits on the door handle.
An answer on a frame with no block in it is a false positive. Errors are over the right and near answers,
in pixels and in mm on the panel (pixels x depth / fx).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from button_press import dome_pattern as dp  # noqa: E402

TOLERANCE = 0.25  # x the top-row pitch (20 mm)
NEAR = 0.5  # the right buttons, not to pressing accuracy (2 px at the 92 cm home view is 5 mm)
HANDLE = -3.88  # the handle's axis, in pitches along the top row from DEFROST
BINS = ["24", "27", "32.5", "34", "35", "approach", "65", "far", "moving", "negative"]
CLOSE = ["24", "27", "32.5", "34", "35"]  # the still looks the press is planned from
COLOURS = {"stock": (255, 128, 0), "model": (0, 0, 255), "model+rim": (255, 0, 255)}


def rim_refine(gray, depth_m, points, fx):
    """The keypoints shifted to the domes' rims, as dome_pattern.detect does to its own fit."""
    h, w = depth_m.shape
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0  # as dome_pattern.candidates: detect() is only given fx
    lo, hi = np.floor(points.min(0)).astype(int), np.ceil(points.max(0)).astype(int)
    patch = depth_m[max(0, lo[1]) : hi[1] + 1, max(0, lo[0]) : hi[0] + 1]
    patch = patch[(patch > 0.1) & (patch < 2.0)]
    u, v = np.round(points[1]).astype(int)
    if patch.size < 5 or not (0 <= u < w and 0 <= v < h):
        return points
    z = float(np.median(patch))
    *n, d = dp._local_plane(depth_m, u, v, z, fx, cx, cy)
    n = np.array(n)
    rays = np.column_stack([(points - [cx, cy]) / fx, np.ones(5)])
    on_panel = rays * (d / (rays @ n))[:, None]
    pitch = float(np.linalg.norm(on_panel[2] - on_panel[0])) / 2
    fit = dp.DomeFit(
        px=dict(zip(dp.NAMES, map(tuple, points), strict=True)),
        s_px=fx * pitch / float(on_panel[1, 2]),
        s_mm=pitch * 1000.0,
        err=0.0,
        z=z,
        region=np.zeros((4, 2)),
        plane=(n, float(d), cx, cy),
    )
    return points + dp._edge_shift(dp._rim_offsets(gray, fit, fx), fit.s_px, dp.RIM_MIN_DOMES)


def judge(row, points):
    """(verdict, per-button pixel error or None) of one answer against the frame's label."""
    if row["keypoints"] is None:
        return ("none" if points is None else "false positive"), None
    if points is None:
        return "missed", None
    truth = np.array(row["keypoints"])
    seen = truth[:, 2] > 0
    error = np.where(seen, np.linalg.norm(points - truth[:, :2], axis=1), np.nan)
    if np.nanmax(error) <= TOLERANCE * row["pitch_px"]:
        return "right", error
    if np.nanmax(error) <= NEAR * row["pitch_px"]:
        return "near", error
    step = (truth[2, :2] - truth[0, :2]) / 2
    along = float((points.mean(0) - truth[1, :2]) @ step) / float(step @ step)
    return ("handle" if abs(along - HANDLE) < 1.5 else "wrong"), error


def table(rows, method):
    lines = [
        f"### {method}",
        "",
        "| bin | frames | right | near | wrong | on handle | missed | false positive "
        "| median px | max px | median mm | max mm |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in BINS:
        chosen = [r for r in rows if r["bin"] == name]
        if not chosen:
            continue
        count = {
            v: sum(r[method]["verdict"] == v for r in chosen)
            for v in ("right", "near", "wrong", "handle", "missed", "false positive")
        }
        good = [r[method] for r in chosen if r[method]["verdict"] in ("right", "near")]
        px = np.array([e for answer in good for e in answer["px"] if e is not None])
        mm = np.array([e for answer in good for e in answer["mm"] if e is not None])
        spread = [f"{f(a):.2f}" if a.size else "-" for a in (px, mm) for f in (np.median, np.max)]
        lines.append(
            f"| {name} | {len(chosen)} | {count['right']} | {count['near']} | {count['wrong']} | {count['handle']} "
            f"| {count['missed']} | "
            f"{count['false positive']} | " + " | ".join(spread) + " |"
        )
    close = [r for r in rows if r["bin"] in CLOSE and r[method]["verdict"] == "right"]
    lines += ["", "Per button, the still looks at 24 to 35 cm (median px / median mm / max mm):", ""]
    for i, name in enumerate(dp.NAMES):
        px = np.array([r[method]["px"][i] for r in close if r[method]["px"][i] is not None])
        mm = np.array([r[method]["mm"][i] for r in close if r[method]["mm"][i] is not None])
        if px.size:
            lines.append(f"- {name}: {np.median(px):.2f} px / {np.median(mm):.2f} mm / {mm.max():.2f} mm")
    return lines + [""]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("real", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--weights")
    cli.add_argument("--conf", type=float, default=0.5)
    cli.add_argument("--runs", nargs="*", help="only the runs whose name ends with one of these")
    args = cli.parse_args()
    (args.out / "overlays").mkdir(parents=True, exist_ok=True)
    labels = [json.loads(line) for line in (args.real / "labels/labels.jsonl").read_text().splitlines()]
    labels = [row for row in labels if row["bin"] in BINS]
    if args.runs:
        labels = [row for row in labels if row["run"].endswith(tuple(args.runs))]
    model = None
    if args.weights:
        from ultralytics import YOLO

        model = YOLO(args.weights)
        model.predict(np.zeros((400, 640, 3), np.uint8), imgsz=640, device="cpu", verbose=False)  # load, warm up
    methods = ["stock"] + (["model", "model+rim"] if model else [])
    took = {m: [] for m in methods}
    rows = []
    for row in labels:
        stem = args.real / "frames" / row["run"] / row["frame"]
        bgr = cv2.imread(f"{stem}_rgb.png")
        depth_m = cv2.imread(f"{stem}_depth.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        fx = row["k"][0]
        answers, score = {}, None
        start = time.perf_counter()
        fit = dp.detect(bgr, depth_m, fx)
        took["stock"].append(time.perf_counter() - start)
        answers["stock"] = None if fit is None else np.array([fit.px[name] for name in dp.NAMES])
        if model:
            start = time.perf_counter()
            result = model.predict(bgr, imgsz=640, conf=args.conf, device="cpu", verbose=False)[0]
            took["model"].append(time.perf_counter() - start)
            answers["model"] = answers["model+rim"] = None
            if len(result.boxes):
                best = int(result.boxes.conf.argmax())
                score = float(result.boxes.conf[best])
                answers["model"] = result.keypoints.xy[best].numpy().astype(float) - 0.5  # to pixel-centre coordinates
                start = time.perf_counter()
                answers["model+rim"] = rim_refine(gray, depth_m, answers["model"], fx)
                took["model+rim"].append(took["model"][-1] + time.perf_counter() - start)
        entry = dict(run=row["run"], index=row["index"], bin=row["bin"], z=row["z"], score=score)
        picture = bgr.copy()
        for point in row["keypoints"] or []:
            cv2.circle(picture, (round(point[0]), round(point[1])), 5, (0, 255, 0), 1)
        for method in methods:
            verdict, error = judge(row, answers[method])
            px = None if error is None else [None if np.isnan(e) else float(e) for e in error]
            mm = None if px is None else [None if e is None else e * row["z"] / fx * 1000.0 for e in px]
            points = None if answers[method] is None else np.round(answers[method], 2).tolist()
            entry[method] = dict(verdict=verdict, px=px, mm=mm, points=points)
            for point in [] if answers[method] is None else answers[method]:
                cv2.drawMarker(picture, (round(point[0]), round(point[1])), COLOURS[method], cv2.MARKER_CROSS, 7, 1)
        note = " ".join(f"{m}:{entry[m]['verdict']}" for m in methods)
        cv2.putText(picture, f"{row['bin']} {note}", (5, 14), 0, 0.42, (0, 0, 255), 1)
        cv2.imwrite(str(args.out / "overlays" / f"{row['run'][-6:]}_{row['index']:02d}.jpg"), picture)
        rows.append(entry)
    lines = [f"# Real wrist frames: {len(rows)} frames, confidence {args.conf}, weights {args.weights}", ""]
    for method in methods:
        lines += table(rows, method)
        times = np.array(took[method]) * 1000.0
        lines += [
            f"Time per frame on this CPU: median {np.median(times):.0f} ms, 95th {np.percentile(times, 95):.0f} ms.",
            "",
        ]
    (args.out / "results.json").write_text(json.dumps(rows, indent=1))
    (args.out / "table.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
