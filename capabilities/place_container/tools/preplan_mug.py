"""Preplan place_mug's map (place_map.py): every spot the middle of the gripper can be put over with the hand perfectly
level, from one level start (mug_path.level_start), and the fastest place found there. Straight to the spot with each
turn of the hand, then through points of a lattice the arm gets to (a search over where the hand can be, level).
Writes <out>/map.npz (with each spot's route and turn) and <out>/plans/.

  python3 tools/preplan_mug.py --urdf robot.urdf --out drink_level \\
      --q0_deg 27.691 -116.73 -171.622 -124.3 -16.074 -60.534 91.277 --workers 12
"""

import argparse
import json
import lzma
import multiprocessing as mp
import pickle
import time
from pathlib import Path

import numpy as np
import preplan

SPEED, LOWER_FROM = 0.6, 0.12
OVERRIDES = {"plan_workers": 0, "go_to_speed_scale": SPEED, "lower_from": LOWER_FROM}
COARSE, FINE = 0.08, 0.02
GRID, HEIGHTS, NEAR = 0.10, (0.43, 0.55), 0.22  # the lattice: m apart, at these heights; a spot's points within NEAR
GX, GY = np.arange(0.15, 1.06, GRID), np.arange(-0.85, 0.86, GRID)
TURN_COST_S = 0.03  # a deg of turn of the hand is worth this much slower a place
G = {}


def _init(urdf, q0, table_z, out):
    from place_container import level_path, mug_path

    preplan._init(urdf, q0, table_z, OVERRIDES)
    model, cap = preplan.G["model"], preplan.G["cap"]
    chair = mug_path.DrinkChair(model)
    cap._chair = lambda model: chair
    R0 = model.fk(q0)[:3, :3]
    G.update(model=model, cap=cap, chair=chair, q0=np.asarray(q0, float), R0=R0, up=level_path.up_in_tool(R0))
    G.update(table_z=float(table_z), out=out)


def _plan(spot, deg, route, swings):
    from place_container import mug_path, plan

    G["chair"].set_container(G["up"])
    try:
        return mug_path.mug_plan(
            G["model"],
            G["chair"],
            G["cap"]._plan_back_out,
            G["q0"],
            G["up"],
            np.asarray(spot, float),
            G["table_z"],
            deg,
            route,
            SPEED,
            LOWER_FROM,
            swings,
        )
    except plan.Refused:
        return None


def _leg(job):
    """(the point, joints there or None): the arm at q_from, straight to the lattice point."""
    from place_container import mug_path, plan

    (x, y, z, deg), q_from = job
    G["chair"].set_container(G["up"])
    try:
        return job[0], mug_path.leg(G["model"], G["chair"], q_from, [x, y, z], mug_path.turned(G["R0"], deg))[-1]
    except plan.Refused:
        return job[0], None


def search(pool, q0, p0, turns):
    """{point: (joints there, the points on the way to it)}: every lattice point the arm gets to from q0 with the hand
    level all the way, fewest legs first."""
    found, frontier = {}, [(None, np.asarray(q0, float), ())]
    while frontier:
        jobs, came = [], {}
        for at, q, way in frontier:
            for node in _around(at, p0, turns):
                if node not in found and node not in came:
                    came[node] = (*way, node)
                    jobs.append((node, q))
        frontier = []
        for node, q in pool.imap_unordered(_leg, jobs, chunksize=2):
            if q is not None:
                found[node] = (q, came[node])
                frontier.append((node, q, came[node]))
    return found


def _around(at, p0, turns):
    """The lattice points one leg from `at` (None: the start, at p0)."""
    if at is None:
        for x in GX:
            for y in GY:
                if np.hypot(x - p0[0], y - p0[1]) < 0.45:
                    for z in HEIGHTS:
                        yield (round(float(x), 3), round(float(y), 3), z, 0)
        return
    x, y, z, deg = at
    for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        nx, ny = round(x + a * GRID, 3), round(y + b * GRID, 3)
        if GX[0] - 1e-6 <= nx <= GX[-1] + 1e-6 and GY[0] - 1e-6 <= ny <= GY[-1] + 1e-6:
            yield (nx, ny, z, deg)
            for nt in turns:
                if abs(nt - deg) == 30:
                    yield (nx, ny, z, nt)
    for nz in HEIGHTS:
        if nz != z:
            yield (x, y, nz, deg)
    for nt in turns:
        if abs(nt - deg) == 30:
            yield (x, y, z, nt)


def _short(way):
    """The route with points on a straight, unturned run left out."""
    pts, out = [np.array(p, float) for p in way], []
    for k, p in enumerate(pts):
        if 0 < k < len(pts) - 1 and np.allclose(p - pts[k - 1], pts[k + 1] - p, atol=1e-6):
            continue
        out.append(tuple(float(v) for v in p))
    return out


def _one(job):
    """(i, turn or None, route, seconds) of the fastest place found at a spot, its plan saved."""
    from place_container import level_path, mug_path, place_map

    i, spot, hints, near = job
    best = None

    def tried(deg, route, swings):
        nonlocal best
        p = _plan(spot, deg, route, swings)
        if p is None:
            return False
        cost = float(p.carry[0][-1]) + TURN_COST_S * abs(deg)
        if best is None or cost < best[0]:
            best = (cost, deg, list(route), p)
        return True

    hints = [(int(d), [tuple(v) for v in r]) for d, r in hints]
    for deg, route in hints[:3]:
        tried(deg, route, mug_path.EASY) or tried(deg, route, level_path.NULL_STEPS)
    for deg in mug_path.TURNS[: 5 if best is not None else 9]:
        if (deg, []) not in hints[:3]:
            tried(deg, (), mug_path.EASY) or (best is None and tried(deg, (), level_path.NULL_STEPS))
    if best is None or best[0] > 12.0:  # none straight, or a slow one
        got = 0
        for node, way in near:
            if tried(int(node[3]), _short(way), mug_path.EASY) or (
                best is None and tried(int(node[3]), _short(way), level_path.NULL_STEPS)
            ):
                got += 1
                if got >= 3:
                    break
    if best is None:
        return i, None, [], 0.0
    _, deg, route, p = best
    (Path(G["out"]) / "plans" / f"{i}.pkl.xz").write_bytes(lzma.compress(pickle.dumps(place_map.encode(p), protocol=4)))
    return i, deg, route, float(p.carry[0][-1])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--urdf", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--q0_deg", type=float, nargs=7, required=True)
    a.add_argument("--table_z", type=float, default=0.193)
    a.add_argument("--x", type=float, nargs=2, default=[0.40, 1.20])
    a.add_argument("--y", type=float, nargs=2, default=[-0.80, 0.70])
    a.add_argument("--workers", type=int, default=12)
    args = a.parse_args()
    from place_container import level_path, mug_path, place_map

    xs, ys = (np.round(np.arange(lo, hi + 1e-9, FINE), 4) for lo, hi in (args.x, args.y))
    X, Y = (v.ravel() for v in np.meshgrid(xs, ys, indexing="ij"))
    out = Path(args.out)
    (out / "plans").mkdir(parents=True, exist_ok=True)
    preplan._init(args.urdf, np.radians(args.q0_deg), args.table_z, OVERRIDES)
    q0 = mug_path.level_start(preplan.G["model"], np.radians(args.q0_deg))
    p0 = preplan.G["model"].fk(q0)[:3, 3]
    print(f"the level start (deg): {np.round(np.degrees(q0), 2).tolist()}", flush=True)
    ok, turn, secs = np.zeros(len(X), bool), np.zeros(len(X), int), np.zeros(len(X))
    route = np.full(len(X), "", dtype="<U800")
    n = round(COARSE / FINE)
    ii, jj = np.divmod(np.arange(len(X)), len(ys))
    is_coarse = (ii % n == 0) & (jj % n == 0)
    t0 = time.monotonic()
    with mp.get_context("fork").Pool(
        args.workers, initializer=_init, initargs=(args.urdf, q0, args.table_z, args.out)
    ) as pool:
        lattice = search(pool, q0, p0, mug_path.TURNS)
        print(f"the arm gets to {len(lattice)} points, {time.monotonic() - t0:.0f} s", flush=True)
        keys = list(lattice)
        nodes = np.array(keys, float)
        legs = np.array([len(lattice[k][1]) for k in keys])

        def near(i):
            d = np.hypot(nodes[:, 0] - X[i], nodes[:, 1] - Y[i])
            k = np.flatnonzero(d < NEAR)
            k = k[np.lexsort((d[k], np.abs(nodes[k, 3]), legs[k]))]
            return [(keys[j], lattice[keys[j]][1]) for j in k[:: max(1, len(k) // 24)]]

        def run(jobs, what):
            for c, (i, deg, r, s) in enumerate(pool.imap_unordered(_one, jobs, chunksize=1)):
                if deg is not None:
                    ok[i], turn[i], secs[i], route[i] = True, deg, s, json.dumps(r) if r else ""
                if c % 400 == 399:
                    print(
                        f"{what} {c + 1} of {len(jobs)}, {int(ok.sum())} plan, {time.monotonic() - t0:.0f} s",
                        flush=True,
                    )

        run([(int(i), (X[i], Y[i]), [], near(i)) for i in np.flatnonzero(is_coarse)], "coarse")
        good = np.flatnonzero(ok)
        print(f"coarse {len(good)} of {int(is_coarse.sum())}, {time.monotonic() - t0:.0f} s", flush=True)
        jobs = []
        for i in np.flatnonzero(~is_coarse):
            d = np.hypot(X[good] - X[i], Y[good] - Y[i])
            hints = []
            for k in good[np.argsort(d)[:4]]:
                h = (int(turn[k]), json.loads(route[k]) if route[k] else [])
                if h not in hints:
                    hints.append(h)
            if d.min() < 0.15:
                jobs.append((int(i), (X[i], Y[i]), hints, near(i)))
        run(jobs, "fine")
    d = dict(
        x=X, y=Y, ok=ok, hand=np.array([mug_path.hand_name(int(t)) if o else "" for t, o in zip(turn, ok, strict=True)])
    )
    d |= dict(turn=turn, route=route, seconds=secs, q0=q0, table_z=args.table_z, step=FINE, speed=SPEED)
    d |= dict(chair_id=place_map.chair_id(level_path.CHAIR_DIR, level_path.CHAIR_LAYERS))
    d |= dict(
        urdf_id=place_map.urdf_id(Path(args.urdf).read_text()), params=json.dumps(preplan._plan_params(OVERRIDES))
    )
    np.savez(out / "map.npz", **d)
    by = int((route != "").sum())
    print(f"{int(ok.sum())} of {len(X)} spots, {by} by a route, carry {np.median(secs[ok]):.1f} s median", flush=True)
    print(f"done in {time.monotonic() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
