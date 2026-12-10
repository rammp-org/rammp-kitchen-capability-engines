"""More spots for a place map (tools/preplan.py): for each spot of a map that didn't plan, a way round. preplan.py's
carries go straight from the start to the spot, and most spots that fail do so because a joint runs into its limit on
that line. Here the carry may first go through a route: points of a lattice over the table (the hand level, turned about
vertical), each leg a straight line searched and checked as the straight carry is (level_path.through), then on to the
spot with each hand direction. The map's own spots and their plans are copied as they are.

  python3 tools/preplan_routes.py --urdf robot.urdf --map counter_gen15 --out counter_gen15_routes --workers 10

--map's start, table_z and speed are kept. Writes <out>/map.npz (--map's, with the new spots and `route`) and
<out>/plans/. Nothing moves; no ROS.
"""

import argparse
import json
import lzma
import multiprocessing as mp
import os
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import preplan

GRID = 0.10  # m between the lattice's points
HEIGHTS = (0.0, 0.12)  # ... over the start's tool height
X, Y = (0.15, 1.05), (-0.85, 0.85)  # ... and where (m, arm_mount)
TURNS = tuple(range(-120, 121, 30))  # deg the hand may be turned from the start's
FIRST = 0.30  # m: the first point is at most this far from the start
NEAR = 0.30  # m: the last one, from where the tool ends up over the spot
TRIES = 24  # routes tried for a spot, after its neighbours'
COARSE = 4  # every this many grid spots first; what worked there is tried first at the rest
KEPT = {}  # (worker) route -> its legs' knots, or why it doesn't plan


def _init(urdf, q0, table_z, speed, out):
    from place_container import level_path, plan

    preplan._init(urdf, q0, table_z, {"plan_workers": 0, "go_to_speed_scale": speed})
    preplan.G["out"] = out
    searched = level_path.through

    def through(model, chair, q_from, route):  # q_from is always the map's start here: each route is searched once
        key = tuple(tuple(v) for v in route)
        if key not in KEPT:
            try:
                KEPT[key] = searched(model, chair, q_from, route)
            except plan.Refused as e:
                KEPT[key] = e
        if isinstance(KEPT[key], plan.Refused):
            raise KEPT[key]
        return list(KEPT[key])

    level_path.through = through


def _leg(job):
    """(point, the joints there, None: not reached): straight from joints q to a lattice point."""
    from scipy.spatial.transform import Rotation

    from place_container import level_path, plan

    (x, y, z, turn), q = job
    G = preplan.G
    G["chair"].set_container(G["up"])
    R = Rotation.from_rotvec([0.0, 0.0, np.radians(turn)]).as_matrix() @ G["model"].fk(G["q0"])[:3, :3]
    try:
        knots = level_path.search_line(
            G["model"], G["chair"], q, np.array([x, y, z]), R, level_path.CARRY_KNOT_M, "leg"
        )
    except plan.Refused:
        return (x, y, z, turn), None
    return (x, y, z, turn), knots[-1]


def _around(at, T0):
    """The lattice points one leg from point `at` (None: from the start, tool pose T0)."""
    heights = [round(float(T0[2, 3]) + h, 3) for h in HEIGHTS]
    if at is None:
        for x in np.arange(*X, GRID):
            for y in np.arange(*Y, GRID):
                if np.hypot(x - T0[0, 3], y - T0[1, 3]) < FIRST:
                    for z in heights:
                        yield round(float(x), 3), round(float(y), 3), z, 0
        return
    x, y, z, turn = at
    for dx in (-GRID, 0, GRID):
        for dy in (-GRID, 0, GRID):
            nx, ny = round(x + dx, 3), round(y + dy, 3)
            if (dx or dy) and X[0] - 1e-6 <= nx <= X[1] + 1e-6 and Y[0] - 1e-6 <= ny <= Y[1] + 1e-6:
                yield nx, ny, z, turn
    for nz in heights:
        if nz != z:
            yield x, y, nz, turn
    for nt in TURNS:
        if abs(nt - turn) == 30:
            yield x, y, z, nt


def lattice(pool, q0, T0):
    """{point: the points on the way to it, itself last}: every lattice point reached from q0, fewest legs first."""
    found, frontier = {}, [(None, np.asarray(q0, float), ())]
    while frontier:
        jobs, way = [], {}
        for at, q, came in frontier:
            for pt in _around(at, T0):
                if pt not in found and pt not in way:
                    way[pt] = (*came, pt)
                    jobs.append((pt, q))
        frontier = []
        for pt, q in pool.imap_unordered(_leg, jobs, chunksize=2):
            if q is not None:
                found[pt] = way[pt]
                frontier.append((pt, q, way[pt]))
    return found


def _short(way):
    """`way` without the points in the middle of a straight, unturned run."""
    out = []
    for k, pt in enumerate(way):
        if 0 < k < len(way) - 1:
            a, b = np.subtract(pt, way[k - 1]), np.subtract(way[k + 1], pt)
            if np.allclose(a, b, atol=1e-6):
                continue
        out.append(tuple(float(c) for c in pt))
    return tuple(out)


def _one(job):
    """(i, hand, route) of the first route and hand direction whose whole place plans ("": none), its plan saved."""
    from place_container import place_map, plan

    i, spot, hints, ways = job
    G = preplan.G
    cap, model, chair, up, q0 = G["cap"], G["model"], G["chair"], G["up"], G["q0"]
    chair.set_container(up)
    cap._hand_first = ""
    spot = np.asarray(spot, float)
    heads = dict(cap._hand_headings(spot))
    tool0 = model.fk(q0)[:3, :3][:, 2]
    start_deg = np.degrees(np.arctan2(tool0[1], tool0[0]))
    reach = model.tip_past_tool + plan.BOWL_RADIUS  # the tool, behind the container's centre
    options = []
    for hand, h in heads.items():
        at = spot - reach * h[:2]
        deg = np.degrees(np.arctan2(h[1], h[0])) - start_deg
        for pt, way in ways.items():
            d = np.hypot(pt[0] - at[0], pt[1] - at[1])
            off = abs((pt[3] - deg + 180) % 360 - 180)
            if d < NEAR and off <= 45:
                options.append((len(_short(way)), d + off / 150, hand, _short(way)))
    options.sort(key=lambda o: o[:2])
    # a hand's nearest few, not one hand's all: a spot out of reach with one is often in reach with another
    picked, per = [], {}
    for _, _, hand, route in options:
        if per.get(hand, 0) < 4:
            per[hand] = per.get(hand, 0) + 1
            picked.append((hand, route))
    for hand, route in dict.fromkeys([*[h for h in hints if h[0] in heads], *picked[:TRIES]]):
        try:
            p = cap._plan_level_sim(
                model, chair, q0, up, spot, G["table_z"], heads[hand], cap.cfg["go_to_speed_scale"], route
            )
        except plan.Refused:
            continue
        (Path(G["out"]) / "plans" / f"{i}.pkl.xz").write_bytes(
            lzma.compress(pickle.dumps(place_map.encode(p), protocol=4))
        )
        return i, hand, route
    return i, "", ()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--urdf", required=True)
    a.add_argument("--map", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = a.parse_args()
    out = Path(args.out)
    shutil.copytree(args.map, out, dirs_exist_ok=True)
    d = dict(np.load(Path(args.map) / "map.npz", allow_pickle=False))
    x, y, ok = d["x"], d["y"], d["ok"].copy()
    hand, route = d["hand"].astype("<U60"), np.full(len(x), "", dtype="<U600")
    init = (args.urdf, d["q0"], float(d["table_z"]), float(d["speed"]), str(out))
    from place_container import place_map

    if str(d["urdf_id"]) != place_map.urdf_id(Path(args.urdf).read_text()):
        raise SystemExit("--urdf isn't the arm model the map was made on")
    preplan._init(*init[:3], {"plan_workers": 0, "go_to_speed_scale": init[3]})
    T0, t0 = preplan.G["model"].fk(d["q0"]), time.monotonic()
    with mp.get_context("fork").Pool(args.workers, initializer=_init, initargs=init) as pool:
        ways = lattice(pool, d["q0"], T0)
        print(f"the arm gets to {len(ways)} points, {time.monotonic() - t0:.0f} s", flush=True)
        ii, jj = (np.round((v - v.min()) / float(d["step"])).astype(int) for v in (x, y))
        coarse = (ii % COARSE == 0) & (jj % COARSE == 0)

        def run(jobs, label):
            for n, (i, name, r) in enumerate(pool.imap_unordered(_one, jobs, chunksize=1), 1):
                if name:
                    ok[i], hand[i], route[i] = True, name, json.dumps(r)
                if n % 50 == 0 or n == len(jobs):
                    print(f"{label} {n}/{len(jobs)}, {int(ok.sum())} plan, {time.monotonic() - t0:.0f} s", flush=True)

        run([(int(i), (x[i], y[i]), [], ways) for i in np.flatnonzero(~ok & coarse)], "coarse")
        new = np.flatnonzero(route != "")
        jobs = []
        for i in np.flatnonzero(~ok & ~coarse):
            by = new[np.argsort(np.hypot(x[new] - x[i], y[new] - y[i]))[:6]]
            hints = [(str(hand[k]), tuple(tuple(v) for v in json.loads(route[k]))) for k in by]
            jobs.append((int(i), (x[i], y[i]), list(dict.fromkeys(hints)), ways))
        run(jobs, "fine")
    d.update(ok=ok, hand=hand, route=route)
    np.savez(out / "map.npz", **d)
    print(f"{out}: {int(ok.sum())} of {len(x)} spots plan, {int((route != '').sum())} by a route", flush=True)


if __name__ == "__main__":
    main()
