"""How small the button model can go: one table row per (weights, input size) on the real frames.

    OMP_NUM_THREADS=4 taskset -c 0-3 uv run python size-sweep.py REAL_DIR OUT_DIR NAME=WEIGHTS@SIZE ...

SIZE is the long side the 640x400 wrist frame is scaled to (640 runs at 640x416). Verdicts are
evaluate.py's: "right" is every labelled button within 5 mm. The close frames are the still
looks at 24 to 35 cm; the errors are theirs, with the 34 and 35 cm looks (the smallest domes a
press is planned from) also on their own. GFLOPs are for the size the network really runs at.
Writes OUT_DIR/table.md and OUT_DIR/results.json. The time is the whole predict call on the
cores this was started on.
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from evaluate import CLOSE, judge
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params

CONF = 0.5
FAR_END = ["34", "35"]


def run(labels, real, weights, size):
    model = YOLO(weights)
    shape = {}
    model.model.model[0].register_forward_pre_hook(lambda _, x: shape.update(hw=tuple(x[0].shape[2:])))
    for _ in range(5):  # load, warm up
        model.predict(np.zeros((400, 640, 3), np.uint8), imgsz=size, device="cpu", verbose=False)
    params, gflops = get_num_params(model.model), get_flops(model.model, 640)  # fused, as it runs
    frames, took = [], []
    for row in labels:
        bgr = cv2.imread(str(real / "frames" / row["run"] / f"{row['frame']}_rgb.png"))
        start = time.perf_counter()
        result = model.predict(bgr, imgsz=size, conf=CONF, device="cpu", verbose=False)[0]
        took.append(time.perf_counter() - start)
        points = None
        if len(result.boxes):
            best = int(result.boxes.conf.argmax())
            points = result.keypoints.xy[best].numpy().astype(float) - 0.5  # to pixel-centre coordinates
        verdict, error = judge(row, points)
        mm = None if error is None else (error[~np.isnan(error)] * row["z"] / row["k"][0] * 1000.0).tolist()
        frames.append(dict(run=row["run"], index=row["index"], bin=row["bin"], verdict=verdict, mm=mm))
    h, w = shape["hw"]
    return dict(
        params=params,
        gflops=gflops * h * w / 640**2,
        shape=[w, h],
        ms=float(np.median(took) * 1000.0),
        frames=frames,
    )


def cells(name, r):
    def count(bins, verdict):
        return sum(f["bin"] in bins and f["verdict"] == verdict for f in r["frames"])

    def mm(bins, f):
        e = [x for fr in r["frames"] if fr["bin"] in bins and fr["verdict"] == "right" for x in fr["mm"]]
        return f"{f(np.array(e)):.2f}" if e else "-"

    n_close = sum(f["bin"] in CLOSE for f in r["frames"])
    n_approach = sum(f["bin"] == "approach" for f in r["frames"])
    n_empty = sum(f["bin"] == "negative" for f in r["frames"])
    every = [f["bin"] for f in r["frames"] if f["bin"] != "negative"]
    bad = {}
    for f in r["frames"]:
        if f["bin"] != "negative" and f["verdict"] not in ("right", "near"):
            bad[f"{f['bin']} {f['verdict']}"] = bad.get(f"{f['bin']} {f['verdict']}", 0) + 1
    return [
        name,
        f"{r['params'] / 1e6:.2f} M",
        f"{r['shape'][0]}x{r['shape'][1]}",
        f"{r['gflops']:.2f}",
        f"{count(CLOSE, 'right')}/{n_close}",
        f"{count(['approach'], 'right')}/{n_approach}",
        str(count(every, "handle")),
        mm(CLOSE, np.median),
        mm(CLOSE, lambda e: np.percentile(e, 95)),
        mm(FAR_END, np.median),
        mm(FAR_END, lambda e: np.percentile(e, 95)),
        f"{count(['negative'], 'false positive')}/{n_empty}",
        f"{r['ms']:.1f}",
        ", ".join(f"{v} {k}" for k, v in sorted(bad.items())) or "-",
    ]


def main():
    real, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    labels = [json.loads(line) for line in (real / "labels/labels.jsonl").read_text().splitlines()]
    store = out / "results.json"
    results = json.loads(store.read_text()) if store.exists() else {}
    for spec in sys.argv[3:]:
        name, rest = spec.split("=")
        weights, size = rest.rsplit("@", 1)
        results[name] = run(labels, real, weights, int(size))
        store.write_text(json.dumps(results))
    head = [
        "variant",
        "params",
        "input",
        "GFLOPs",
        "close right",
        "approach right",
        "on handle",
        "median mm",
        "95th mm",
        "34-35 cm median mm",
        "34-35 cm 95th mm",
        "false positives",
        "ms/frame",
        "wrong or missed (all bins)",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    lines += ["| " + " | ".join(cells(name, r)) + " |" for name, r in results.items()]
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
