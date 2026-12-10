"""Label the five button centres in the real wrist frames (the held-out test set).

    uv run python label-real.py FRAMES_DIR real-seeds.json OUT_DIR

The microwave does not move during a run and the camera's pose is in /tf, so one careful
labelling per still-arm cluster covers the run:

  cluster   frames taken with the arm still. The seeds (by eye, +-3 px; for a run's later
            clusters the reference cluster's centres through /tf) are refined on the
            cluster's temporal mean to the centre of each button's dark gap circle, then all five
            are checked against one affine map of the 3-over-2 layout (a button's own residual
            says how far its circle fit is off). A far cluster ("use": "rigid") takes the metric
            layout measured in the closest look ("template") laid on its circle fits instead.
  3D        the reference cluster's centres are put on the panel plane fitted to its depth and
            taken to arm_mount; every other frame starts from them projected through /tf.
  search    that projection is good to a few pixels near the staged poses and about one button
            pitch off from the home view (hand-eye and timing), so the 3-over-2 pattern is
            searched for round it (dark discs on the lighter panel), then each button's circle
            is fitted where it is large enough and the metric layout laid on the fits.
  by hand   a per-frame entry in the seeds overrides this: `at` (where the top-middle button
            is, to start the search from), `points`, `vis`, `bin` or `drop`.

Writes OUT_DIR/labels.jsonl and one enlarged overlay per frame under OUT_DIR/overlays to check
by eye. Keypoint order is dome_pattern.NAMES; visibility 2 seen, 1 hidden, 0 out of the frame.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

NAMES = ("power_level", "wgt_time_defrost", "timer_clock", "stop_eco", "start_30s")
LAYOUT = np.array([[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [-0.53, 0.97], [0.52, 0.97]])  # dome_pattern.LAYOUT
UP = 6  # the circle fit works on the image enlarged this much
GAP_FRAC = (0.28, 0.44)  # dark gap radius / top-row pitch, searched
BOX_PAD = 0.6  # block box = the keypoints' bounds padded by this x the pitch
ZOOM = 7


def load(run_dir, row):
    rgb = cv2.imread(str(run_dir / f"{row['frame']}_rgb.png"))
    depth = cv2.imread(str(run_dir / f"{row['frame']}_depth.png"), cv2.IMREAD_UNCHANGED)
    return rgb, depth.astype(np.float32) / 1000.0


def circle_fit(gray, seed, pitch):
    """Centre of the dark circle round a button: the (centre, radius) where the image on the
    circle is darkest against the panel just outside it. None when the button is too small."""
    r_lo, r_hi = GAP_FRAC[0] * pitch * UP, GAP_FRAC[1] * pitch * UP
    if r_lo < 2.5 * UP:
        return None
    half = int(pitch * 0.9)
    x0, y0 = int(round(seed[0])) - half, int(round(seed[1])) - half
    patch = gray[y0 : y0 + 2 * half + 1, x0 : x0 + 2 * half + 1]
    big = cv2.GaussianBlur(cv2.resize(patch, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC), (0, 0), UP * 0.4)
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    reach = int(0.25 * pitch * UP)
    c0 = (seed[0] - x0 + 0.5) * UP - 0.5, (seed[1] - y0 + 0.5) * UP - 0.5
    best = (-1e9, None)
    for r in np.arange(r_lo, r_hi, 1.0):
        ring = np.zeros((2 * reach + 1, 2 * reach + 1), np.float32)
        for k, sign in ((1.0, -1.0), (1.3, 1.0)):  # panel outside minus the gap
            for t in th:
                dx, dy = k * r * np.cos(t), k * r * np.sin(t)
                m = np.float32([[1, 0, -(c0[0] + dx - reach)], [0, 1, -(c0[1] + dy - reach)]])
                ring += sign * cv2.warpAffine(big, m, ring.shape[::-1], flags=cv2.INTER_LINEAR)
        iy, ix = np.unravel_index(int(ring.argmax()), ring.shape)
        if ring[iy, ix] > best[0]:
            best = (float(ring[iy, ix]), (c0[0] + ix - reach, c0[1] + iy - reach, r))
    cx, cy, r = best[1]
    return np.array([(cx + 0.5) / UP - 0.5 + x0, (cy + 0.5) / UP - 0.5 + y0]), r / UP


def layout_fit(points):
    """Affine map of LAYOUT onto the points: the fitted points and each point's residual (px)."""
    a = np.column_stack([LAYOUT, np.ones(5)])
    m, *_ = np.linalg.lstsq(a, points, rcond=None)
    fitted = a @ m
    return fitted, np.linalg.norm(points - fitted, axis=1)


def plane(depth, points, pitch, k):
    """Panel plane n.X = d (camera frame) from the depth round the block, off the chrome."""
    fx, fy, cx, cy = k
    lo, hi = points.min(0) - 1.2 * pitch, points.max(0) + 1.2 * pitch
    vs, us = np.mgrid[int(lo[1]) : int(hi[1]), int(lo[0]) : int(hi[0])]
    vs, us = vs.ravel(), us.ravel()
    ok = (us >= 0) & (us < depth.shape[1]) & (vs >= 0) & (vs < depth.shape[0])
    vs, us = vs[ok], us[ok]
    z = depth[vs, us]
    off = np.min(np.hypot(us[:, None] - points[:, 0], vs[:, None] - points[:, 1]), axis=1) > 0.45 * pitch
    ok = off & (z > 0.1) & (z < 2.5)
    us, vs, z = us[ok], vs[ok], z[ok]
    keep = np.abs(z - np.median(z)) < 0.03
    for _ in range(2):  # inverse depth is linear in the pixel on a plane
        a = np.column_stack([(us[keep] - cx) / fx, (vs[keep] - cy) / fy, np.ones(int(keep.sum()))])
        m, *_ = np.linalg.lstsq(a, 1.0 / z[keep], rcond=None)
        full = np.column_stack([(us - cx) / fx, (vs - cy) / fy, np.ones(len(us))])
        keep = np.abs(z - 1.0 / (full @ m)) < 0.004
    return m / np.linalg.norm(m), 1.0 / np.linalg.norm(m), int(keep.sum())


def on_plane(points, n, d, k):
    fx, fy, cx, cy = k
    rays = np.column_stack([(points[:, 0] - cx) / fx, (points[:, 1] - cy) / fy, np.ones(len(points))])
    return rays * (d / (rays @ n))[:, None]


def in_plane(xyz, n):
    """The points as 2D coordinates on their plane: x along the top row, origin the top-middle button."""
    e1 = xyz[2] - xyz[0]
    e1 -= n * (e1 @ n)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return np.column_stack([(xyz - xyz[1]) @ e1, (xyz - xyz[1]) @ e2]), (e1, e2)


def rigid_fit(template, xyz, n, use=None):
    """The metric template (from the closest look) laid on the measured points `use` by an
    in-plane rotation and shift only: 3 numbers from up to 10, where single fits are 1-2 px off."""
    use = slice(None) if use is None else use
    flat, (e1, e2) = in_plane(xyz, n)
    ca, cb = template[use].mean(0), flat[use].mean(0)
    u, _, vt = np.linalg.svd((template[use] - ca).T @ (flat[use] - cb))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    moved = (template - ca) @ (u @ vt) + cb
    return xyz[1] + moved[:, :1] * e1 + moved[:, 1:] * e2


def pattern_search(gray, points, pitch, reach, use):
    """Shift and small rotation of the five points that puts them on five dark discs: the
    darkest sixth of the panel ring round each point minus the mean of the disc at it, averaged
    over the points in the frame (`use`: which of the five count)."""
    r_in, r_out = 0.33 * pitch, (0.46 * pitch, 0.62 * pitch)
    size = int(np.ceil(r_out[1])) * 2 + 1
    yy, xx = np.mgrid[:size, :size] - size // 2
    rr = np.hypot(xx, yy)
    disc = (rr <= r_in).astype(np.float32)
    turn_of = np.arctan2(yy, xx)
    sectors = []  # the panel must be lighter on every side: a shadow edge or a slot has dark sides
    for a in np.arange(-np.pi, np.pi, np.pi / 3):
        kern = ((rr >= r_out[0]) & (rr <= r_out[1]) & (turn_of >= a) & (turn_of < a + np.pi / 3)).astype(np.float32)
        sectors.append(cv2.filter2D(gray, cv2.CV_32F, kern / kern.sum()))
    score = np.min(sectors, axis=0) - cv2.filter2D(gray, cv2.CV_32F, disc / disc.sum())
    h, w = gray.shape
    centre = points.mean(0)

    def turn(angle):
        c, s_ = np.cos(angle), np.sin(angle)
        return (points - centre) @ np.array([[c, s_], [-s_, c]]) + centre

    def value(q):
        ok = (q[:, 0] > 2) & (q[:, 0] < w - 3) & (q[:, 1] > 2) & (q[:, 1] < h - 3) & use
        if ok.sum() < 3:
            return -1e9
        at = cv2.remap(score, q[ok, 0].astype(np.float32)[None], q[ok, 1].astype(np.float32)[None], cv2.INTER_LINEAR)
        return float(at.mean())

    pad = cv2.copyMakeBorder(score, reach, reach, reach, reach, cv2.BORDER_CONSTANT, value=0.0)
    seen = cv2.copyMakeBorder(np.ones_like(score), reach, reach, reach, reach, cv2.BORDER_CONSTANT, value=0.0)
    best = (-1e9, 0.0, np.zeros(2))
    for angle in np.radians(np.arange(-8, 8.1, 1.0)):  # whole-pixel shifts, every angle
        total, count = np.zeros((2 * reach + 1, 2 * reach + 1), np.float32), np.zeros((2 * reach + 1,) * 2, np.float32)
        for u, v in np.round(turn(angle)).astype(int)[use]:
            if 0 <= u < w and 0 <= v < h:
                total += pad[v : v + 2 * reach + 1, u : u + 2 * reach + 1]
                count += seen[v : v + 2 * reach + 1, u : u + 2 * reach + 1]
        mean = np.where(count >= 3, total / np.maximum(count, 1), -1e9)
        iy, ix = np.unravel_index(int(mean.argmax()), mean.shape)
        if mean[iy, ix] > best[0]:
            best = (float(mean[iy, ix]), angle, np.array([ix - reach, iy - reach], float))
    fine = (-1e9, None)
    for angle in best[1] + np.radians(np.arange(-1, 1.01, 0.25)):  # then a quarter pixel and degree
        turned = turn(angle) + best[2]
        for dy in np.arange(-1.5, 1.51, 0.25):
            for dx in np.arange(-1.5, 1.51, 0.25):
                val = value(turned + (dx, dy))
                if val > fine[0]:
                    fine = (val, turned + (dx, dy))
    return (points, 0.0) if fine[1] is None else (fine[1], fine[0])


def search_label(gray, seed, cam, k, template, reach=2.6, only=None):
    """Label one frame (or a cluster's mean) starting from the /tf projection `seed` of the
    reference centres, whose camera-frame points `cam` give the panel plane. `reach` is the
    search radius in button pitches; `only` names the buttons to go by when the fingertips hide
    the others."""
    pitch = float(np.linalg.norm(seed[2] - seed[0]) / 2)
    counted = np.isin(np.arange(5), range(5) if only is None else only)
    points, score = pattern_search(gray, seed, pitch, int(min(max(4, reach * pitch), 28)), counted)
    n = np.linalg.svd(cam - cam.mean(0))[2][2]
    n = n if n[2] > 0 else -n
    d = float(n @ cam.mean(0))
    h, w = gray.shape
    inside = (points[:, 0] > pitch) & (points[:, 0] < w - pitch) & (points[:, 1] > pitch) & (points[:, 1] < h - pitch)
    inside &= counted
    fits = [circle_fit(gray, q, pitch) if ok else None for q, ok in zip(points, inside, strict=True)]
    use = np.array([f is not None for f in fits])
    if use.sum() >= 3:
        measured = np.array([f[0] if f else q for f, q in zip(fits, points, strict=True)])
        points = project(rigid_fit(template, on_plane(measured, n, d, k), n, use), k)
    return points, score, int(use.sum())


def project(xyz_cam, k):
    fx, fy, cx, cy = k
    return np.column_stack([fx * xyz_cam[:, 0] / xyz_cam[:, 2] + cx, fy * xyz_cam[:, 1] / xyz_cam[:, 2] + cy])


def range_bin(z):
    """The report's bin of a still frame outside the labelled clusters, by its range."""
    near = min((24, 27, 32.5, 35), key=lambda b: abs(b / 100 - z))
    return f"{near:g}" if abs(near / 100 - z) < 0.015 else "far" if z > 0.8 else "65"


def overlay(rgb, points, vis, title, path):
    c = points.mean(0) if points is not None else np.array([320.0, 200.0])
    half = 55 if points is None else int(max(30, 1.3 * np.ptp(points, axis=0).max()))
    x0, y0 = int(max(0, min(c[0] - half, 640 - 2 * half))), int(max(0, min(c[1] - half, 400 - 2 * half)))
    crop = rgb[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    z = max(2, min(ZOOM, 700 // (2 * half)))
    big = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    both = np.hstack([big, big.copy()])  # the right half stays clean to compare
    if points is not None:
        for (u, v), seen in zip(points, vis, strict=True):
            p = int(round((u - x0 + 0.5) * z)), int(round((v - y0 + 0.5) * z))
            colour = (0, 255, 0) if seen == 2 else (0, 165, 255)
            cv2.line(both, (p[0] - 3 * z, p[1]), (p[0] + 3 * z, p[1]), colour, 1)
            cv2.line(both, (p[0], p[1] - 3 * z), (p[0], p[1] + 3 * z), colour, 1)
    cv2.putText(both, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    cv2.imwrite(str(path), both, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    frames, seeds, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    template = None
    with (out / "labels.jsonl").open("w") as labels:
        # the run with the closest look first: its metric layout is the template for the others
        for run, spec in sorted(
            seeds.items(), key=lambda item: not any(c.get("template") for c in item[1]["clusters"])
        ):
            run_dir = frames / run
            rows = [json.loads(line) for line in (run_dir / "frames.jsonl").read_text().splitlines()]
            done, world = {}, None
            for cluster in spec["clusters"]:
                i0, i1 = cluster["frames"]
                stack = [load(run_dir, rows[i]) for i in range(i0, i1 + 1)]
                mean = np.mean([s[0] for s in stack], axis=0)
                gray = cv2.cvtColor(mean.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
                k = rows[i0]["k"]
                if "seed" not in cluster:  # a later look of the run: search from the /tf projection
                    cam = (np.linalg.inv(np.array(rows[i0]["pose"])) @ world.T).T[:, :3]
                    points, score, n_fit = search_label(gray, project(cam, k), cam, k, template)
                    print(
                        f"{run} {cluster['bin']:>5} frames {i0}-{i1}: searched, pattern score {score:.1f}, "
                        f"{n_fit} circle fits, moved {np.linalg.norm(points - project(cam, k), axis=1).mean():.1f} px "
                        f"from the /tf projection, range {cam[1][2] * 100:.1f} cm"
                    )
                    for i in range(i0, i1 + 1):
                        done[i] = dict(
                            points=points,
                            vis=cluster.get("vis", [2] * 5),
                            bin=cluster["bin"],
                            source="cluster",
                            z=float(cam[1][2]),
                        )
                    continue
                seed = np.array(cluster["seed"], float)
                pitch = float(np.linalg.norm(seed[2] - seed[0]) / 2)
                fits = [circle_fit(gray, s, pitch) for s in seed]
                points = np.array([f[0] if f else s for f, s in zip(fits, seed, strict=True)])
                fitted, miss = layout_fit(points)
                if cluster.get("use") == "layout":  # the affine layout, where single circles are weak
                    points = fitted
                elif cluster.get("use") == "seed":
                    points = seed
                depth = np.median([s[1] for s in stack], axis=0)
                n, d, used = plane(depth, points, pitch, k)
                xyz = on_plane(points, n, d, k)
                if cluster.get("template"):
                    template = in_plane(xyz, n)[0]
                    print("  template mm", np.round(template * 1000, 2).tolist())
                if cluster.get("use") == "rigid":
                    xyz = rigid_fit(template, xyz, n)
                    moved = project(xyz, k)
                    off = np.round(np.linalg.norm(moved - points, axis=1), 2).tolist()
                    print(f"  rigid template vs circle fits px {off}")
                    points = moved
                mm = np.linalg.norm(xyz[[0, 2, 4]] - xyz[[1, 1, 3]], axis=1) * 1000
                print(
                    f"{run} {cluster['bin']:>5} frames {i0}-{i1}: range {xyz[1][2] * 100:.1f} cm, normal dist "
                    f"{d * 100:.1f} cm, tilt {np.degrees(np.arccos(abs(n[2]))):.0f} deg, plane pts {used}, "
                    f"circle fit {'yes' if fits[0] else 'no'}, layout miss px {np.round(miss, 2).tolist()}, "
                    f"pitch L {mm[0]:.2f} R {mm[1]:.2f} bottom {mm[2]:.2f} mm"
                )
                vis = cluster.get("vis", [2] * 5)
                for i in range(i0, i1 + 1):
                    done[i] = dict(points=points, vis=vis, bin=cluster["bin"], source="cluster", z=float(xyz[1][2]))
                if cluster.get("reference"):
                    world = (np.array(rows[i0]["pose"]) @ np.column_stack([xyz, np.ones(5)]).T).T
            hand = spec.get("frames", {})
            for i, row in enumerate(rows):
                entry = hand.get(str(i), {})
                if entry.get("skip"):  # neither a labelled block nor a frame without one: left out
                    continue
                if i in done and not entry:
                    lab = done[i]
                elif entry.get("drop") or world is None:
                    lab = dict(points=None, vis=None, bin="negative", source="hand", z=0.0)
                else:
                    cam = (np.linalg.inv(np.array(row["pose"])) @ world.T).T[:, :3]
                    points = project(cam, row["k"])
                    score, n_fit = 0.0, 0
                    if cam[:, 2].min() > 0.05 and not entry.get("raw"):
                        gray = cv2.cvtColor(load(run_dir, row)[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
                        if "at" in entry:  # by eye: where the top-middle button is, +-3 px
                            points = points + (np.array(entry["at"]) - points[1])
                        points, score, n_fit = search_label(
                            gray, points, cam, row["k"], template, 0.6 if "at" in entry else 2.6, entry.get("only")
                        )
                    if "points" in entry:
                        points = np.array(entry["points"], float)
                    inside = (points[:, 0] >= 0) & (points[:, 0] < 640) & (points[:, 1] >= 0) & (points[:, 1] < 400)
                    vis = [int(v) if ok else 0 for v, ok in zip(entry.get("vis", [2] * 5), inside, strict=True)]
                    if cam[:, 2].min() <= 0.05 or not inside.any():
                        lab = dict(points=None, vis=None, bin="negative", source="projected", z=0.0)
                    else:
                        lab = dict(
                            points=points,
                            vis=vis,
                            source="hand" if entry else "searched",
                            z=float(cam[1][2]),
                            score=score,
                            n_fit=n_fit,
                            bin=entry.get("bin", "moving" if row["joint_speed"] > 0.02 else range_bin(cam[1][2])),
                        )
                rgb, _ = load(run_dir, row)
                title = (
                    f"{run[-6:]} #{i} {lab['bin']} {lab['source']} v{row['joint_speed']:.2f} z{lab['z']:.2f} "
                    f"s{lab.get('score', 0):.0f} c{lab.get('n_fit', 0)}"
                )
                overlay(rgb, lab["points"], lab["vis"], title, out / "overlays" / f"{run}_{i:02d}.jpg")
                record = dict(
                    run=run,
                    index=i,
                    frame=row["frame"],
                    bin=lab["bin"],
                    source=lab["source"],
                    still=row["joint_speed"] < 0.02,
                    z=lab["z"],
                    k=row["k"],
                    keypoints=None,
                    box=None,
                )
                if lab["points"] is not None:
                    p = lab["points"]
                    pitch = float(np.linalg.norm(p[2] - p[0]) / 2)
                    lo, hi = p.min(0) - BOX_PAD * pitch, p.max(0) + BOX_PAD * pitch
                    record["keypoints"] = [[float(u), float(v), s] for (u, v), s in zip(p, lab["vis"], strict=True)]
                    record["box"] = [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]
                    record["pitch_px"] = pitch
                print(json.dumps(record), file=labels)


if __name__ == "__main__":
    main()
