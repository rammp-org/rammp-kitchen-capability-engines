"""Preplan a place map for place_here's map picker (place_map.py): the level place's own planning (node._place_level's
search over the hand directions, node._plan_level_sim: the carry, the approach, the line down and the back-out, every
timed sample checked against the padded chair and user boxes, joint limits and speeds, the container's tilt and height)
at every grid spot, from one start pose, at one table height. Nothing moves; no ROS; cuRobo's end checks are not run
here (the node runs them at Place here, and remembers the spots that passed).

Writes <out>/map.npz (x, y, ok, hand, t, why, q0, table_z, step) and <out>/plans/<i>.pkl.xz, each spot's plan exactly
as it was checked (place_map.encode: loads with any numpy). Copy <out> to <state_dir>/maps/<name> on the robot and set
place_map to <name>.

In the place_container image (the driver's URDF from a run's bag: /arm/robot_description):
  python3 tools/preplan.py --urdf robot.urdf --out counter_gen15 --table_z 0.193 \\
      --q0_deg 29.93 -117.89 -178.58 -127.31 2.11 -64.73 -14.48 --x 0.40 1.30 --y -0.80 0.70 --step 0.02 --workers 8 \\
      --speed 0.6

--table_z is the place's table_z (the table's height plus table_z_bias); --q0_deg the joints (deg, as the driver
reports them) the grab leaves the arm in.
"""

import argparse
import ast
import json
import lzma
import multiprocessing as mp
import os
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

METHODS = {"_plan_level_sim", "_plan_back_out", "_hand_headings", "_chair"}
G = {}


def _capability_class():
    """node.Capability with only the planning methods (node.py imports ROS at module level)."""
    import rammp_arm

    import place_container
    from place_container import level_path, plan

    node_py = Path(place_container.__file__).with_name("node.py")
    tree = ast.parse(node_py.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Capability")
    cls.bases, cls.decorator_list = [], []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    scope = dict(np=np, plan=plan, level_path=level_path, rammp_arm=rammp_arm, SimpleNamespace=SimpleNamespace)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(node_py), "exec"), scope)
    params = {}
    for n in tree.body:  # the node's defaults (PARAMS = {...}), for the planning parameters
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "PARAMS" for t in n.targets):
            for k, v in zip(n.value.keys, n.value.values, strict=True):
                try:
                    params[ast.literal_eval(k)] = ast.literal_eval(v)
                except ValueError:  # a default computed from a module (plan.MAX_ADJUST_DEG, ...)
                    pass
    return scope["Capability"], params


def _plan_params(overrides):
    """place_map.PLAN_PARAMS' values the plans are made with (_init's cfg)."""
    from place_container import place_map, plan

    cfg = {
        "tip_past_tool": plan.TIP_PAST_TOOL,
        "pitch_deg": plan.PLACE_PITCH_DEG,
        **_capability_class()[1],
        **overrides,
    }
    return {n: cfg[n] for n in place_map.PLAN_PARAMS}


def _init(urdf, q0, table_z, overrides):
    from capability_engine import sim

    from place_container import level_path, plan

    sim.set_model_provider(lambda: Path(urdf).read_text())
    cls, params = _capability_class()
    cap = cls()
    cap.cfg = {**params, **overrides}
    model = plan.Model(cap.cfg.get("tip_past_tool", plan.TIP_PAST_TOOL), cap.cfg.get("pitch_deg", plan.PLACE_PITCH_DEG))
    chair = cap._chair(model)
    up = level_path.up_in_tool(model.fk(q0)[:3, :3])
    G.update(cap=cap, model=model, chair=chair, up=up, q0=np.asarray(q0, float), table_z=float(table_z))


def _one(job):
    """(i, ok, hand, seconds, why): the first hand direction whose whole place plans, its plan saved."""
    from place_container import place_map, plan

    i, spot, out = job
    cap, model, chair, up, q0 = G["cap"], G["model"], G["chair"], G["up"], G["q0"]
    chair.set_container(up)
    cap._hand_first = ""
    t0, tried = time.monotonic(), []
    for name, heading in cap._hand_headings(np.asarray(spot, float)):
        try:
            p = cap._plan_level_sim(
                model, chair, q0, up, np.asarray(spot, float), G["table_z"], heading, cap.cfg["go_to_speed_scale"]
            )
        except plan.Refused as e:
            tried.append(f"{name}: {e}")
            continue
        (Path(out) / "plans" / f"{i}.pkl.xz").write_bytes(lzma.compress(pickle.dumps(place_map.encode(p), protocol=4)))
        return i, True, name, time.monotonic() - t0, ""
    return i, False, "", time.monotonic() - t0, ("no hand angle plans -- " + " | ".join(tried))[:600]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--urdf", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--table_z", type=float, required=True)
    a.add_argument("--q0_deg", type=float, nargs=7, required=True)
    a.add_argument("--x", type=float, nargs=2, default=[0.40, 1.30])
    a.add_argument("--y", type=float, nargs=2, default=[-0.80, 0.70])
    a.add_argument("--step", type=float, default=0.02)
    a.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a.add_argument("--speed", type=float, required=True, help="go_to_speed_scale the robot's node runs at (its params)")
    args = a.parse_args()
    out = Path(args.out)
    (out / "plans").mkdir(parents=True, exist_ok=True)
    q0 = np.radians(args.q0_deg)
    xs = np.round(np.arange(args.x[0], args.x[1] + 1e-9, args.step), 4)
    ys = np.round(np.arange(args.y[0], args.y[1] + 1e-9, args.step), 4)
    spots = [(float(x), float(y)) for x in xs for y in ys]
    overrides = {"plan_workers": 0, "go_to_speed_scale": args.speed}
    t0, res = time.monotonic(), []
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers, initializer=_init, initargs=(args.urdf, q0, args.table_z, overrides)) as pool:
        jobs = [(i, s, str(out)) for i, s in enumerate(spots)]
        for k, r in enumerate(pool.imap_unordered(_one, jobs, chunksize=2)):
            res.append(r)
            if (k + 1) % 100 == 0 or k + 1 == len(spots):
                print(
                    f"{k + 1}/{len(spots)} spots, {sum(x[1] for x in res)} plan, {time.monotonic() - t0:.0f} s",
                    flush=True,
                )
    res.sort()
    from place_container import level_path, place_map

    np.savez(
        out / "map.npz",
        x=[spots[r[0]][0] for r in res],
        y=[spots[r[0]][1] for r in res],
        ok=[r[1] for r in res],
        hand=[r[2] for r in res],
        t=[r[3] for r in res],
        why=[r[4] for r in res],
        q0=q0,
        table_z=args.table_z,
        step=args.step,
        # what the plans were made with: the node runs a stored plan only when all of these are its own
        speed=args.speed,
        chair_id=place_map.chair_id(level_path.CHAIR_DIR, level_path.CHAIR_LAYERS),
        urdf_id=place_map.urdf_id(Path(args.urdf).read_text()),
        params=json.dumps(_plan_params(overrides)),
    )
    print(f"{out}: {sum(r[1] for r in res)} of {len(res)} spots plan, {time.monotonic() - t0:.0f} s")


if __name__ == "__main__":
    main()
