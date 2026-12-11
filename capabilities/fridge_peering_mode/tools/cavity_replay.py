# ruff: noqa: T201 -- a command-line tool: it reports on stdout
"""The cavity fit (cavity_fit.py) over recorded wrist depth frames, off the robot.

    uv run --no-project --with numpy python3 \\
        capabilities/fridge_peering_mode/tools/cavity_replay.py /tmp/fpm_cavity/20261211-101502

The frames: a directory the shadow recorded (cavity_shadow.py: track.jsonl and frame_*.npz; its
header's front seeds the cold start, as on the robot), or one .npz of a whole recording: depth
(n, h, w) in m, K (3, 3), and the camera's pose in arm.frame per frame as T (n, 4, 4) or R
(n, 3, 3) with t (n, 3), and optionally stamp_s (n), the frames' times in s (the camera's speed:
a frame taken while it moves counts for less).

--blind: no seed (search everywhere in view). --seed x,y,yaw_deg: the back wall's centre to
search round. --every n: use every nth frame. --json: the last box as JSON on the last line.

Prints the box every --print frames with what it stands on, then the last box, each filter of the
bank, and the time per frame on this machine.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fridge_peering_mode import cavity_fit as cf  # noqa: E402


def load(path: Path):
    """(frames [(depth m, K, T, stamp ns or None)], header or None)."""
    if path.is_dir():
        head = None
        track = path / "track.jsonl"
        if track.exists():
            head = json.loads(track.read_text().splitlines()[0])
        frames = []
        for f in sorted(path.glob("frame_*.npz")):
            z = np.load(f)
            frames.append((z["depth_mm"].astype(float) * 1e-3, z["K"], z["T"], int(z["stamp_ns"])))
        return frames, head
    z = np.load(path)
    n = len(z["depth"])
    if "T" in z:
        Ts = z["T"]
    else:
        Ts = np.tile(np.eye(4), (n, 1, 1))
        Ts[:, :3, :3], Ts[:, :3, 3] = z["R"], z["t"]
    stamps = [int(t * 1e9) for t in z["stamp_s"]] if "stamp_s" in z else [None] * n
    return [(z["depth"][i], z["K"], Ts[i], stamps[i]) for i in range(n)], None


def line(c: cf.Cavity) -> str:
    return (
        f"back ({c.back[0]:.4f}, {c.back[1]:+.4f}) yaw {c.yaw_deg:+.2f} deg width {c.width:.4f} "
        f"| sd yaw {c.sd_yaw_deg:.2f} deg depth {c.sd_depth * 1e3:.1f} lateral "
        f"{c.sd_lateral * 1e3:.1f} width {c.sd_width * 1e3:.1f} mm | {c.frames} frames, "
        f"{c.views:.1f} views | {c.walls}{', pinned' if c.pinned else ''}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("frames", type=Path)
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--seed")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--print", type=int, default=10, dest="print_every")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    frames, head = load(args.frames)
    frames = frames[:: max(args.every, 1)]
    if not frames:
        print(f"no frames in {args.frames}")
        return 1
    seed = None
    front = None if head is None else head.get("front")
    if args.seed:
        x, y, yaw = (float(v) for v in args.seed.split(","))
        seed = (x, y, np.radians(yaw))
    elif front is not None and not args.blind:
        seed = cf.seed_from_front(front, head["inner_depth"])
    print(f"{len(frames)} frames; cold start {'blind' if seed is None else f'seeded at {seed}'}")

    tracker, ms, cold_ms, cavity = cf.CavityTracker(), [], [], None
    for i, (depth, K, T, stamp) in enumerate(frames):
        cold = not tracker.bank
        t0 = time.perf_counter()
        cavity = tracker.add(depth, K, T, seed, stamp)
        (cold_ms if cold else ms).append((time.perf_counter() - t0) * 1e3)
        if i % args.print_every == 0 or i == len(frames) - 1:
            cam = np.asarray(T)[:3, 3]
            what = "no back wall in view" if cavity is None else line(cavity)
            print(f"{i:4d} camera ({cam[0]:.2f}, {cam[1]:+.2f}, {cam[2]:.2f}) | {what}")
    if cavity is None:
        print("no box")
        return 1
    print("\nthe bank at the end (evidence: what the rays said of each over the run):")
    for k, f in enumerate(tracker.bank):
        yaw, centre, width = f.box()
        mark = "*" if k == tracker._best else " "
        print(
            f" {mark} start width {f.width0:.2f} -> width {width:.4f} back ({centre[0]:.4f}, "
            f"{centre[1]:+.4f}) yaw {np.degrees(yaw):+.2f} deg, seen {f.seen}, evidence "
            f"{f.evidence:.0f}"
        )
    print(f"\nlast: {line(cavity)}; restarts {tracker.restarts}")
    print(f"      the last frame's rays on it: {cavity.to_json()['audit']}")
    if front is not None:
        vs = cf.versus_front(cavity, front, head["inner_depth"], head["inner_width"])
        print(
            f"      the recorded front's model is off by depth {vs['depth'] * 1e3:+.0f} mm, "
            f"lateral {vs['lateral'] * 1e3:+.0f} mm, yaw {vs['yaw_deg']:+.1f} deg, width "
            f"{vs['width'] * 1e3:+.0f} mm"
        )
    cold = ", ".join(f"{v:.0f}" for v in cold_ms)
    per = f"median {np.median(ms):.1f}, max {np.max(ms):.1f}" if ms else "none"
    print(f"time here: cold start(s) {cold} ms; per frame {per} ms")
    if args.json:
        print(json.dumps(cavity.to_json()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
